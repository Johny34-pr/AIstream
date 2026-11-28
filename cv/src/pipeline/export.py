"""Exporter module for publishing pipeline output via WebSocket or JSON files.

Handles rate-limited publishing of events and statistics to a WebSocket endpoint,
with graceful degradation when the connection is unavailable. Always accumulates
session data and writes to a JSON file on close() as a file export fallback.
"""

from dataclasses import asdict, is_dataclass
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import websockets
import websockets.sync.client

from ..config import RuntimeConfig

logger = logging.getLogger(__name__)


class Exporter:
    """Exports pipeline events and statistics via WebSocket with rate limiting.

    The Exporter buffers events between publish intervals and sends them in
    batches at the configured publish_fps rate. If the WebSocket connection
    is unavailable, it logs errors and continues processing (graceful degradation).

    Additionally, all published events are accumulated during the session and
    written to a JSON file on close() as a file export fallback.

    Attributes:
        config: RuntimeConfig with publish_url, publish_fps, and output settings.
        _ws: WebSocket connection instance, or None if not connected.
        _event_buffer: List of buffered events waiting to be published.
        _last_publish_time: Timestamp of the last successful publish.
        _publish_interval: Minimum seconds between publishes (1 / publish_fps).
        _connected: Whether the WebSocket connection is active.
        _match_id: Current match identifier for file export naming.
        _session_events: All events accumulated during the session for file export.
        _last_stats: Most recent stats snapshot for file export.
    """

    def __init__(self, config: RuntimeConfig) -> None:
        """Initialize the Exporter with WebSocket connection and rate limiting.

        Args:
            config: RuntimeConfig containing publish_url, publish_fps,
                    debug flag, and output_dir settings.
        """
        self.config = config

        # Rate limiting setup
        self._publish_interval: float = 1.0 / max(config.publish_fps, 1)
        self._last_publish_time: float = 0.0

        # Event buffer for batching between publish intervals
        self._event_buffer: List[Dict[str, Any]] = []

        # Frame tracking for message format
        self._last_frame_id: Optional[int] = None

        # WebSocket connection state
        self._ws: Optional[websockets.sync.client.ClientConnection] = None
        self._connected: bool = False

        # WebSocket reconnection parameters
        self._max_reconnect_attempts: int = 5
        self._reconnect_base_delay: float = 1.0  # seconds
        self._reconnect_max_delay: float = 30.0  # seconds
        self._last_reconnect_attempt: float = 0.0
        self._reconnect_attempt_count: int = 0

        # File export state - accumulate all session data
        self._match_id: str = "unknown"
        self._session_events: List[Dict[str, Any]] = []
        self._last_stats: Dict[str, Any] = {}

        # Attempt initial WebSocket connection
        self._connect()

    def _connect(self) -> None:
        """Establish WebSocket connection to the configured publish_url.

        Logs errors and continues if connection fails (graceful degradation).
        The pipeline will continue to operate without WebSocket publishing.
        """
        try:
            self._ws = websockets.sync.client.connect(
                self.config.publish_url,
                open_timeout=5,
                close_timeout=5,
            )
            self._connected = True
            logger.info(f"WebSocket connected to {self.config.publish_url}")
        except (OSError, websockets.exceptions.WebSocketException) as e:
            self._ws = None
            self._connected = False
            logger.warning(
                f"Failed to connect WebSocket to {self.config.publish_url}: {e}. "
                "Exporter will continue without WebSocket publishing."
            )
        except Exception as e:
            self._ws = None
            self._connected = False
            logger.warning(
                f"Unexpected error connecting to {self.config.publish_url}: {e}. "
                "Exporter will continue without WebSocket publishing."
            )

    def _should_publish(self, current_time: Optional[float] = None) -> bool:
        """Check if enough time has elapsed since the last publish.

        Args:
            current_time: Optional timestamp to use (defaults to time.time()).

        Returns:
            True if the publish interval has elapsed, False otherwise.
        """
        if current_time is None:
            current_time = time.time()
        return (current_time - self._last_publish_time) >= self._publish_interval

    @property
    def connected(self) -> bool:
        """Whether the WebSocket connection is currently active."""
        return self._connected

    @property
    def event_buffer(self) -> List[Dict[str, Any]]:
        """Current contents of the event buffer (read-only access)."""
        return list(self._event_buffer)

    def set_match_id(self, match_id: str) -> None:
        """Set the match identifier used for file export naming.

        Args:
            match_id: Unique identifier for the current match.
        """
        self._match_id = match_id

    @staticmethod
    def _serialize_event(ev: Any) -> Any:
        """Convert dataclass Event objects into JSON-serializable dicts while keeping dicts unchanged."""
        if isinstance(ev, dict):
            return ev
        if is_dataclass(ev):
            d = asdict(ev)
            if "position" in d and isinstance(d["position"], (list, tuple)):
                d["position"] = [float(x) for x in d["position"]]
            return d
        return ev

    def publish(self, payload: Dict[str, Any]) -> None:
        """Buffer events and publish at the configured rate.

        Events from the payload are added to the internal buffer. When the
        publish interval has elapsed, all buffered events are sent as a batch.
        If no events occurred since the last publish, a heartbeat message is
        sent containing only the current stats.

        All events are also accumulated in the session for file export on close().

        Args:
            payload: Dictionary containing 'events' list, 'stats' dict,
                     and optionally 'frame_id' (int).
        """
        # Buffer incoming events
        events = [self._serialize_event(e) for e in payload.get("events", [])]
        if events:
            self._event_buffer.extend(events)
            # Accumulate for file export
            self._session_events.extend(events)

        # Track latest stats for file export
        stats = payload.get("stats", {})
        if stats:
            self._last_stats = stats
            # Extract match_id from stats if available
            if "match_id" in stats and stats["match_id"]:
                self._match_id = stats["match_id"]

        # Track the latest frame_id for inclusion in published messages
        frame_id = payload.get("frame_id")
        if frame_id is not None:
            self._last_frame_id = frame_id

        # Check if it's time to publish
        current_time = time.time()
        if not self._should_publish(current_time):
            return

        # Build the publish message with buffered events (or heartbeat if empty)
        message: Dict[str, Any] = {
            "timestamp": current_time,
            "frame_id": getattr(self, "_last_frame_id", None),
            "events": self._event_buffer,
            "stats": stats,
        }

        # Attempt to send via WebSocket (sends heartbeat even when no events)
        self._send_message(message)

        # Update state regardless of send success
        self._last_publish_time = current_time
        self._event_buffer = []

    def _send_message(self, message: Dict[str, Any]) -> None:
        """Send a JSON message over the WebSocket connection.

        Handles connection errors gracefully by logging and attempting
        reconnection with exponential backoff.

        Args:
            message: Dictionary to serialize and send as JSON.
        """
        # If not connected, attempt reconnection with backoff
        if not self._connected or self._ws is None:
            self._attempt_reconnect()
            if not self._connected:
                return

        try:
            self._ws.send(json.dumps(message, default=str))
            # Reset reconnect counter on successful send
            self._reconnect_attempt_count = 0
        except (websockets.exceptions.ConnectionClosed,
                websockets.exceptions.WebSocketException) as e:
            logger.warning(f"WebSocket send failed: {e} — will attempt reconnection")
            self._connected = False
            self._ws = None
            # Attempt immediate reconnection
            self._attempt_reconnect()
        except Exception as e:
            logger.warning(f"Unexpected error sending WebSocket message: {e}")
            self._connected = False
            self._ws = None

    def _attempt_reconnect(self) -> None:
        """Attempt to reconnect to the WebSocket endpoint with exponential backoff.

        Uses exponential backoff to avoid overwhelming the server. Logs each
        attempt and gives up after max_reconnect_attempts consecutive failures.
        """
        if self._reconnect_attempt_count >= self._max_reconnect_attempts:
            # Only log periodically to avoid log spam
            return

        # Compute backoff delay
        delay = min(
            self._reconnect_base_delay * (2 ** self._reconnect_attempt_count),
            self._reconnect_max_delay
        )

        # Check if enough time has passed since last attempt
        current_time = time.time()
        if (current_time - self._last_reconnect_attempt) < delay:
            return

        self._last_reconnect_attempt = current_time
        self._reconnect_attempt_count += 1

        logger.info(
            f"WebSocket reconnection attempt {self._reconnect_attempt_count}/"
            f"{self._max_reconnect_attempts} to {self.config.publish_url}"
        )

        try:
            self._ws = websockets.sync.client.connect(
                self.config.publish_url,
                open_timeout=5,
                close_timeout=5,
            )
            self._connected = True
            self._reconnect_attempt_count = 0
            logger.info(f"WebSocket reconnected successfully to {self.config.publish_url}")
        except (OSError, websockets.exceptions.WebSocketException) as e:
            self._ws = None
            self._connected = False
            logger.warning(
                f"WebSocket reconnection attempt {self._reconnect_attempt_count} failed: {e}"
            )
            if self._reconnect_attempt_count >= self._max_reconnect_attempts:
                logger.warning(
                    f"WebSocket reconnection failed after {self._max_reconnect_attempts} "
                    f"attempts — giving up. Pipeline will continue without WebSocket publishing."
                )
        except Exception as e:
            self._ws = None
            self._connected = False
            logger.warning(f"Unexpected error during WebSocket reconnection: {e}")

    def close(self) -> None:
        """Flush remaining buffer and close the WebSocket connection.

        Writes all accumulated session data to a JSON file in the configured
        output_dir, then sends any remaining buffered events via WebSocket
        before closing. Safe to call multiple times.

        File export writes to: `{output_dir}/match_{match_id}.json`
        """
        # Include any remaining buffered events in session data
        # Note: Events in _event_buffer were already added to _session_events
        # during publish(). We only need to flush the buffer for WebSocket send.

        # Write accumulated session data to JSON file
        self._write_session_file()

        # Flush remaining events via WebSocket
        if self._event_buffer and self._connected:
            message = {
                "timestamp": time.time(),
                "frame_id": self._last_frame_id,
                "events": self._event_buffer,
                "stats": {},
            }
            self._send_message(message)
            self._event_buffer = []

        # Close WebSocket connection
        if self._ws is not None:
            try:
                self._ws.close()
                logger.info("WebSocket connection closed")
            except Exception as e:
                logger.warning(f"Error closing WebSocket connection: {e}")
            finally:
                self._ws = None
                self._connected = False

    def _write_session_file(self) -> None:
        """Write accumulated session events and stats to a JSON file.

        Creates the output directory if it doesn't exist. Writes to
        `{output_dir}/match_{match_id}.json`.
        """
        if not self._session_events and not self._last_stats:
            logger.info("No session data to export to file")
            return

        # Create output directory if it doesn't exist
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build output filename
        filename = f"match_{self._match_id}.json"
        output_path = output_dir / filename

        # Build session export data
        session_data = {
            "match_id": self._match_id,
            "export_timestamp": time.time(),
            "events": self._session_events,
            "stats": self._last_stats,
        }

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(session_data, f, indent=2, default=str)
            logger.info(f"Session data exported to {output_path}")
        except (OSError, IOError) as e:
            logger.error(f"Failed to write session file {output_path}: {e}")
