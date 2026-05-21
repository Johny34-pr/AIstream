"""Unit tests for the Exporter module.

Covers:
- File export fallback (Req 11.5, 11.6)
- Rate limiting / publish frequency (Req 11.1)
- Message formatting / JSON structure (Req 11.2)
- Event batching between publish intervals (Req 11.4)
- WebSocket error handling / graceful degradation (Req 11.6)
- Heartbeat messages when no events occurred (Req 11.3)
"""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

from cv.src.config import RuntimeConfig
from cv.src.pipeline.export import Exporter


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Provide a temporary output directory for file export tests."""
    return str(tmp_path / "output")


@pytest.fixture
def config(tmp_output_dir):
    """Create a RuntimeConfig with a temporary output directory."""
    return RuntimeConfig(
        publish_url="ws://localhost:9999",  # Non-existent to force fallback
        publish_fps=10,
        output_dir=tmp_output_dir,
    )


@pytest.fixture
def exporter(config):
    """Create an Exporter instance with WebSocket connection mocked to fail."""
    with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError("Connection refused")):
        exp = Exporter(config)
    return exp


@pytest.fixture
def connected_exporter(config):
    """Create an Exporter with a mocked successful WebSocket connection."""
    mock_ws = MagicMock()
    with patch("cv.src.pipeline.export.websockets.sync.client.connect", return_value=mock_ws):
        exp = Exporter(config)
    return exp, mock_ws


class TestFileExportFallback:
    """Tests for file export fallback when WebSocket is unavailable."""

    def test_session_events_accumulated_on_publish(self, exporter):
        """Events published are accumulated in session for file export."""
        events = [{"type": "pocket", "track_id": 1}]
        exporter.publish({"events": events, "stats": {}})

        assert len(exporter._session_events) == 1
        assert exporter._session_events[0] == events[0]

    def test_multiple_publishes_accumulate(self, exporter):
        """Multiple publish calls accumulate all events in session."""
        exporter.publish({"events": [{"type": "pocket", "track_id": 1}], "stats": {}})
        exporter.publish({"events": [{"type": "collision", "track_id_1": 2, "track_id_2": 3}], "stats": {}})

        assert len(exporter._session_events) == 2

    def test_close_writes_json_file(self, exporter, tmp_output_dir):
        """close() writes accumulated session data to a JSON file."""
        exporter.set_match_id("match_001")
        exporter.publish({"events": [{"type": "pocket", "track_id": 1}], "stats": {"balls_on_table": 15}})

        exporter.close()

        output_path = Path(tmp_output_dir) / "match_match_001.json"
        assert output_path.exists()

        with open(output_path) as f:
            data = json.load(f)

        assert data["match_id"] == "match_001"
        assert len(data["events"]) == 1
        assert data["events"][0]["type"] == "pocket"
        assert data["stats"]["balls_on_table"] == 15

    def test_close_creates_output_directory(self, exporter, tmp_output_dir):
        """close() creates the output directory if it doesn't exist."""
        assert not Path(tmp_output_dir).exists()

        exporter.set_match_id("test_match")
        exporter.publish({"events": [{"type": "pocket"}], "stats": {}})
        exporter.close()

        assert Path(tmp_output_dir).exists()

    def test_filename_format(self, exporter, tmp_output_dir):
        """File export uses format match_{match_id}.json."""
        exporter.set_match_id("game_42")
        exporter.publish({"events": [{"type": "collision"}], "stats": {}})
        exporter.close()

        output_path = Path(tmp_output_dir) / "match_game_42.json"
        assert output_path.exists()

    def test_match_id_extracted_from_stats(self, exporter, tmp_output_dir):
        """match_id is extracted from stats payload if present."""
        exporter.publish({
            "events": [{"type": "pocket"}],
            "stats": {"match_id": "auto_detected_123", "balls_on_table": 14},
        })
        exporter.close()

        output_path = Path(tmp_output_dir) / "match_auto_detected_123.json"
        assert output_path.exists()

    def test_set_match_id(self, exporter):
        """set_match_id updates the match identifier."""
        exporter.set_match_id("my_match")
        assert exporter._match_id == "my_match"

    def test_close_with_no_data_does_not_write_file(self, exporter, tmp_output_dir):
        """close() with no accumulated data does not create a file."""
        exporter.close()

        output_dir = Path(tmp_output_dir)
        if output_dir.exists():
            assert list(output_dir.iterdir()) == []

    def test_close_flushes_remaining_buffer(self, exporter, tmp_output_dir):
        """close() includes remaining buffered events in file export."""
        exporter.set_match_id("flush_test")

        # Publish with rate limiting preventing immediate send
        exporter._last_publish_time = time.time() + 1000  # Far future
        exporter.publish({"events": [{"type": "pocket", "track_id": 5}], "stats": {"balls_on_table": 10}})

        # Events should be in buffer but not yet in session (rate limited)
        # Actually they ARE in session because publish always accumulates
        exporter.close()

        output_path = Path(tmp_output_dir) / "match_flush_test.json"
        assert output_path.exists()

        with open(output_path) as f:
            data = json.load(f)

        # The event should be in the file (accumulated during publish + buffer flush)
        assert len(data["events"]) >= 1

    def test_default_match_id_is_unknown(self, exporter, tmp_output_dir):
        """Default match_id is 'unknown' when not set."""
        exporter.publish({"events": [{"type": "test"}], "stats": {}})
        exporter.close()

        output_path = Path(tmp_output_dir) / "match_unknown.json"
        assert output_path.exists()

    def test_file_export_works_without_websocket(self, config):
        """File export works even when WebSocket is completely unavailable."""
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError("Connection refused")):
            exp = Exporter(config)

        assert not exp.connected

        exp.set_match_id("offline_match")
        exp.publish({"events": [{"type": "pocket", "track_id": 1}], "stats": {"balls_on_table": 15}})
        exp.publish({"events": [{"type": "collision", "track_id_1": 2, "track_id_2": 3}], "stats": {"balls_on_table": 15}})
        exp.close()

        output_path = Path(config.output_dir) / "match_offline_match.json"
        assert output_path.exists()

        with open(output_path) as f:
            data = json.load(f)

        assert data["match_id"] == "offline_match"
        assert len(data["events"]) == 2
        assert data["stats"]["balls_on_table"] == 15


class TestRateLimiting:
    """Tests for rate limiting / publish frequency (Requirement 11.1)."""

    def test_publish_interval_computed_from_fps(self, config):
        """Publish interval is 1/publish_fps seconds."""
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError):
            exp = Exporter(config)
        # publish_fps=10 → interval=0.1s
        assert exp._publish_interval == pytest.approx(0.1)

    def test_publish_interval_custom_fps(self, tmp_output_dir):
        """Custom publish_fps produces correct interval."""
        cfg = RuntimeConfig(publish_url="ws://localhost:9999", publish_fps=5, output_dir=tmp_output_dir)
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError):
            exp = Exporter(cfg)
        assert exp._publish_interval == pytest.approx(0.2)

    def test_should_publish_respects_interval(self, exporter):
        """_should_publish returns False before interval elapses."""
        exporter._last_publish_time = 100.0
        # Before interval (0.1s) has elapsed
        assert exporter._should_publish(current_time=100.05) is False
        # After interval has elapsed
        assert exporter._should_publish(current_time=100.11) is True

    def test_messages_not_sent_before_interval(self, connected_exporter):
        """Messages are not sent via WebSocket before the publish interval elapses."""
        exp, mock_ws = connected_exporter
        # Set last publish to now so interval hasn't elapsed
        exp._last_publish_time = time.time()

        exp.publish({"events": [{"type": "pocket"}], "stats": {}})

        # WebSocket send should NOT have been called (interval not elapsed)
        mock_ws.send.assert_not_called()

    def test_messages_sent_after_interval(self, connected_exporter):
        """Messages are sent via WebSocket after the publish interval elapses."""
        exp, mock_ws = connected_exporter
        # Set last publish far in the past so interval has elapsed
        exp._last_publish_time = 0.0

        exp.publish({"events": [{"type": "pocket"}], "stats": {"balls_on_table": 14}})

        # WebSocket send should have been called
        mock_ws.send.assert_called_once()

    def test_publish_fps_zero_defaults_to_one(self, tmp_output_dir):
        """publish_fps of 0 is clamped to 1 to avoid division by zero."""
        cfg = RuntimeConfig(publish_url="ws://localhost:9999", publish_fps=0, output_dir=tmp_output_dir)
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError):
            exp = Exporter(cfg)
        # max(0, 1) = 1, so interval = 1.0
        assert exp._publish_interval == pytest.approx(1.0)


class TestMessageFormatting:
    """Tests for message formatting / JSON structure (Requirement 11.2)."""

    def test_message_contains_required_fields(self, connected_exporter):
        """Published message contains timestamp, frame_id, events, and stats."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0  # Force publish

        exp.publish({
            "events": [{"type": "pocket", "track_id": 1}],
            "stats": {"balls_on_table": 14},
            "frame_id": 42,
        })

        mock_ws.send.assert_called_once()
        sent_data = json.loads(mock_ws.send.call_args[0][0])

        assert "timestamp" in sent_data
        assert "frame_id" in sent_data
        assert "events" in sent_data
        assert "stats" in sent_data

    def test_message_timestamp_is_numeric(self, connected_exporter):
        """Timestamp in published message is a numeric value (epoch seconds)."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [], "stats": {}, "frame_id": 1})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert isinstance(sent_data["timestamp"], float)

    def test_message_frame_id_matches_payload(self, connected_exporter):
        """frame_id in published message matches the last provided frame_id."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [], "stats": {}, "frame_id": 99})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert sent_data["frame_id"] == 99

    def test_message_events_is_list(self, connected_exporter):
        """Events field in published message is a list."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [{"type": "collision"}], "stats": {}})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert isinstance(sent_data["events"], list)

    def test_message_stats_is_dict(self, connected_exporter):
        """Stats field in published message is a dictionary."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [], "stats": {"balls_on_table": 15}})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert isinstance(sent_data["stats"], dict)
        assert sent_data["stats"]["balls_on_table"] == 15

    def test_message_is_valid_json(self, connected_exporter):
        """Published message is valid JSON."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [{"type": "pocket"}], "stats": {"x": 1}})

        raw = mock_ws.send.call_args[0][0]
        # Should not raise
        parsed = json.loads(raw)
        assert isinstance(parsed, dict)


class TestEventBatching:
    """Tests for event batching between publish intervals (Requirement 11.4)."""

    def test_events_buffered_when_interval_not_elapsed(self, connected_exporter):
        """Events are buffered when publish interval has not elapsed."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = time.time()  # Just published

        exp.publish({"events": [{"type": "pocket", "track_id": 1}], "stats": {}})
        exp.publish({"events": [{"type": "collision", "track_id_1": 2, "track_id_2": 3}], "stats": {}})

        # Nothing sent yet
        mock_ws.send.assert_not_called()
        # Events are in the buffer
        assert len(exp.event_buffer) == 2

    def test_buffered_events_sent_as_batch(self, connected_exporter):
        """All buffered events are sent together when interval elapses."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = time.time()  # Just published

        # Buffer multiple events
        exp.publish({"events": [{"type": "pocket", "track_id": 1}], "stats": {}})
        exp.publish({"events": [{"type": "collision", "track_id_1": 2, "track_id_2": 3}], "stats": {}})

        # Now force interval to elapse
        exp._last_publish_time = 0.0
        exp.publish({"events": [{"type": "pocket", "track_id": 4}], "stats": {"balls_on_table": 12}})

        # Should have sent all 3 events in one batch
        mock_ws.send.assert_called_once()
        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert len(sent_data["events"]) == 3

    def test_buffer_cleared_after_publish(self, connected_exporter):
        """Event buffer is cleared after a successful publish."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0  # Force publish

        exp.publish({"events": [{"type": "pocket"}], "stats": {}})

        # Buffer should be empty after publish
        assert len(exp.event_buffer) == 0

    def test_buffer_accumulates_across_multiple_calls(self, exporter):
        """Buffer accumulates events from multiple publish calls."""
        exporter._last_publish_time = time.time() + 1000  # Prevent publishing

        exporter.publish({"events": [{"type": "pocket"}], "stats": {}})
        exporter.publish({"events": [{"type": "collision"}], "stats": {}})
        exporter.publish({"events": [{"type": "pocket"}], "stats": {}})

        assert len(exporter.event_buffer) == 3


class TestWebSocketErrorHandling:
    """Tests for WebSocket error handling / graceful degradation (Requirement 11.6)."""

    def test_connection_failure_sets_not_connected(self, config):
        """Failed WebSocket connection sets connected=False."""
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=OSError("Connection refused")):
            exp = Exporter(config)
        assert exp.connected is False

    def test_connection_success_sets_connected(self, config):
        """Successful WebSocket connection sets connected=True."""
        mock_ws = MagicMock()
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", return_value=mock_ws):
            exp = Exporter(config)
        assert exp.connected is True

    def test_send_failure_marks_disconnected(self, connected_exporter):
        """WebSocket send failure marks connection as disconnected."""
        import websockets.exceptions
        exp, mock_ws = connected_exporter
        mock_ws.send.side_effect = websockets.exceptions.ConnectionClosed(None, None)
        exp._last_publish_time = 0.0

        # Should not raise
        exp.publish({"events": [{"type": "pocket"}], "stats": {}})

        assert exp.connected is False

    def test_send_failure_does_not_crash(self, connected_exporter):
        """WebSocket send failure does not crash the exporter."""
        exp, mock_ws = connected_exporter
        mock_ws.send.side_effect = Exception("Network error")
        exp._last_publish_time = 0.0

        # Should not raise any exception
        exp.publish({"events": [{"type": "pocket"}], "stats": {}})
        # Exporter continues to work
        assert exp.connected is False

    def test_publish_continues_after_disconnect(self, connected_exporter):
        """Exporter continues buffering events after WebSocket disconnect."""
        exp, mock_ws = connected_exporter
        mock_ws.send.side_effect = Exception("Network error")
        exp._last_publish_time = 0.0

        # First publish triggers disconnect
        exp.publish({"events": [{"type": "pocket"}], "stats": {}})
        assert exp.connected is False

        # Subsequent publishes still buffer events for session
        exp.publish({"events": [{"type": "collision"}], "stats": {}})
        assert len(exp._session_events) == 2

    def test_unexpected_exception_during_connect(self, config):
        """Unexpected exception during connect is handled gracefully."""
        with patch("cv.src.pipeline.export.websockets.sync.client.connect", side_effect=RuntimeError("Unexpected")):
            exp = Exporter(config)
        assert exp.connected is False


class TestHeartbeatMessages:
    """Tests for heartbeat messages when no events occurred (Requirement 11.3)."""

    def test_heartbeat_sent_when_no_events(self, connected_exporter):
        """Heartbeat message is sent when no events occurred since last publish."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0  # Force publish

        # Publish with no events, only stats
        exp.publish({"events": [], "stats": {"balls_on_table": 15}})

        # Should still send a message (heartbeat)
        mock_ws.send.assert_called_once()
        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert sent_data["events"] == []
        assert sent_data["stats"]["balls_on_table"] == 15

    def test_heartbeat_contains_current_stats(self, connected_exporter):
        """Heartbeat message contains the current stats snapshot."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        stats = {"balls_on_table": 12, "shots_taken": 5, "total_collisions": 3}
        exp.publish({"events": [], "stats": stats})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert sent_data["stats"] == stats

    def test_heartbeat_has_timestamp(self, connected_exporter):
        """Heartbeat message includes a timestamp."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        before = time.time()
        exp.publish({"events": [], "stats": {"balls_on_table": 15}})
        after = time.time()

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert before <= sent_data["timestamp"] <= after

    def test_heartbeat_has_frame_id(self, connected_exporter):
        """Heartbeat message includes the last known frame_id."""
        exp, mock_ws = connected_exporter
        exp._last_publish_time = 0.0

        exp.publish({"events": [], "stats": {}, "frame_id": 200})

        sent_data = json.loads(mock_ws.send.call_args[0][0])
        assert sent_data["frame_id"] == 200
