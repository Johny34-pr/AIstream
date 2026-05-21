"""Pipeline orchestrator module for the CV pipeline.

Coordinates all pipeline components (FrameSource, Detector, Tracker,
EventDetector, StatsEngine, Exporter) and manages debug visualization.
"""

import logging
import sys
import time

import cv2

from ..config import AppConfig
from .capture import FrameSource
from .detect import Detector
from .track import Tracker
from .events import EventDetector, PocketEvent, CollisionEvent, PinKnockdownEvent
from .table_detect import TableDetector
from .pin_detect import PinDetector
from .stats import StatsEngine
from .export import Exporter

logger = logging.getLogger(__name__)


class Pipeline:
    """Main pipeline orchestrator that initializes and coordinates all components.

    Accepts an AppConfig and initializes the 6 pipeline components:
    FrameSource, Detector, Tracker, EventDetector, StatsEngine, and Exporter.
    Sets up debug visualization window when debug mode is enabled.

    Attributes:
        config: AppConfig containing camera, model, runtime, and table configs.
        source: FrameSource for video frame ingestion.
        detector: Detector for YOLO-based ball detection.
        tracker: Tracker for multi-object tracking with Kalman filtering.
        event_detector: EventDetector for pocket and collision events.
        stats_engine: StatsEngine for statistics computation.
        exporter: Exporter for JSON/WebSocket publishing.
    """

    DEBUG_WINDOW_NAME = "AIstream"

    def __init__(self, config: AppConfig) -> None:
        """Initialize the pipeline with all components.

        Accepts an AppConfig which contains camera, model, runtime, and table
        configurations. Initializes all 6 pipeline components and sets up
        debug visualization window if debug mode is enabled.

        Args:
            config: AppConfig object with all pipeline configuration sections.

        Raises:
            SystemExit: If a fatal component initialization error occurs
                        (e.g., model weights not found).
        """
        self.config = config
        logger.info("Pipeline initialization started")

        # Initialize Frame Source
        try:
            self.source = FrameSource(config.camera)
            logger.info("FrameSource initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize FrameSource: {e}")
            sys.exit(1)

        # Initialize Table Detector (auto-detects table area)
        try:
            self.table_detector = TableDetector(config.model)
            logger.info("TableDetector initialized successfully")
        except Exception as e:
            logger.warning(f"TableDetector init failed, using config bounds: {e}")
            self.table_detector = None

        # Initialize Detector (color-based ball detection)
        try:
            self.detector = Detector(config.model)
            logger.info("Detector initialized successfully")
        except Exception as e:
            logger.error(f"Fatal: Failed to initialize Detector - {e}")
            sys.exit(1)

        # Initialize Tracker
        try:
            self.tracker = Tracker()
            logger.info("Tracker initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Tracker: {e}")
            sys.exit(1)

        # Initialize Pin Detector (Magyar Bábus Biliárd — auto-detects pins)
        try:
            self.pin_detector = PinDetector(
                table_bounds=config.table.bounds
            )
            logger.info("PinDetector initialized successfully (auto-detection mode)")
        except Exception as e:
            logger.warning(f"PinDetector init failed: {e}")
            self.pin_detector = None

        # Initialize Event Detector with table configuration
        try:
            table_config = {
                "bounds": config.table.bounds,
                "pockets": config.table.pockets,
                "pins": config.table.pins,
                "game_type": config.table.game_type,
                "collision_threshold": config.table.collision_threshold,
            }
            self.event_detector = EventDetector(table_bounds=table_config)
            logger.info("EventDetector initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize EventDetector: {e}")
            sys.exit(1)

        # Initialize Stats Engine with output_dir for JSON persistence
        try:
            self.stats_engine = StatsEngine(output_dir=config.runtime.output_dir)
            logger.info("StatsEngine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize StatsEngine: {e}")
            sys.exit(1)

        # Initialize Exporter
        try:
            self.exporter = Exporter(config.runtime)
            logger.info("Exporter initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Exporter: {e}")
            sys.exit(1)

        # Set up debug visualization window if debug mode is enabled
        if config.runtime.debug:
            cv2.namedWindow(self.DEBUG_WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            logger.info(
                f"Debug mode enabled - visualization window '{self.DEBUG_WINDOW_NAME}' created"
            )

        logger.info("Pipeline initialization completed - all components ready")

    def run(self) -> None:
        """Execute the main pipeline loop.

        Iterates over frames from the source, runs detection, tracking,
        event detection, statistics computation, and exports results.
        In debug mode, displays frames in a visualization window and
        terminates gracefully on 'q' key press.

        Error handling:
            - Individual frame processing errors are logged and skipped.
            - KeyboardInterrupt (Ctrl+C) triggers graceful shutdown.
            - Exporter.close() is always called on exit to flush buffers.
            - Pipeline start/end and summary statistics are logged.
        """
        frame_id = 0
        errors = 0
        events_total = 0
        start_time = time.time()

        logger.info("Pipeline execution started")

        try:
            for frame in self.source.frames():
                frame_id += 1

                try:
                    # Auto-detect table bounds (updates periodically)
                    if self.table_detector is not None:
                        table_bounds = self.table_detector.detect_table(frame)
                        # Update event detector and pin detector bounds dynamically
                        self.event_detector.table_bounds = table_bounds
                        if self.pin_detector is not None:
                            self.pin_detector.table_bounds = table_bounds
                    
                    # Detect balls (color-based)
                    detections = self.detector.detect(frame)
                    tracks = self.tracker.update(detections)
                    events = self.event_detector.update(tracks, frame_id=frame_id, 
                                                        timestamp=frame_id / 30.0)
                    
                    # Detect pin state changes (Magyar Bábus Biliárd)
                    pin_events = []
                    if self.pin_detector is not None:
                        pin_events = self.pin_detector.update(frame, frame_id=frame_id)
                        # Convert pin knockdown events to scoring events
                        for pe in pin_events:
                            if pe["event_type"] == "pin_knockdown":
                                from .events import PinKnockdownEvent
                                pin_name = pe["pin_name"]
                                pin_pos = self.pin_detector.pins[pin_name].position
                                events.append(PinKnockdownEvent(
                                    track_id=0,
                                    pin_name=pin_name,
                                    position=pin_pos,
                                    timestamp=frame_id / 30.0,
                                    frame_id=frame_id
                                ))
                    
                    stats = self.stats_engine.update(events, tracks=tracks)
                    payload = {"events": events, "stats": stats, "frame_id": frame_id}
                    self.exporter.publish(payload)

                    events_total += len(events)

                except Exception as e:
                    errors += 1
                    logger.warning(
                        f"Error processing frame {frame_id}, skipping: {e}"
                    )
                    continue

                # Log progress periodically (every 100 frames)
                if frame_id % 100 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_id / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"Processed {frame_id} frames "
                        f"({fps:.1f} FPS, {errors} errors, {events_total} events)"
                    )

                if self.config.runtime.debug:
                    if self._render_debug(frame, detections, tracks, events, stats):
                        logger.info("User requested quit via debug window")
                        break

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user (Ctrl+C)")

        finally:
            # Graceful shutdown: always close exporter and clean up
            elapsed = time.time() - start_time
            fps = frame_id / elapsed if elapsed > 0 else 0

            logger.info(
                f"Pipeline execution finished — "
                f"{frame_id} frames processed in {elapsed:.1f}s "
                f"({fps:.1f} FPS), {events_total} events detected, "
                f"{errors} frame errors"
            )

            self.exporter.close()

            if self.config.runtime.debug:
                cv2.destroyAllWindows()

    def _render_debug(self, frame, detections, tracks, events, stats) -> bool:
        """Render full debug visualization on the frame and display it.

        Draws bounding boxes, track IDs, trajectory lines, event markers,
        and a stats overlay on the frame. Displays the annotated frame in
        the debug window and checks for 'q' key press to quit.

        Only called when debug mode is enabled.

        Args:
            frame: The current frame (numpy array, BGR or RGB).
            detections: List of Detection objects from the current frame.
            tracks: List of Track objects from the tracker.
            events: List of event objects (PocketEvent or CollisionEvent).
            stats: Dictionary with current match statistics.

        Returns:
            True if the user pressed 'q' to quit, False otherwise.
        """
        # Work on a copy to avoid modifying the original frame
        debug_frame = frame.copy()

        # 0. Draw detected table bounds (green dashed rectangle)
        if self.table_detector is not None and self.table_detector.bounds is not None:
            tb = self.table_detector.bounds
            # Draw table boundary as green rectangle
            cv2.rectangle(debug_frame, 
                         (tb["x_min"], tb["y_min"]), 
                         (tb["x_max"], tb["y_max"]), 
                         (0, 200, 0), 1)
            # Label
            cv2.putText(debug_frame, 
                       f"Table (auto-detected, conf={self.table_detector.confidence:.2f})",
                       (tb["x_min"], tb["y_min"] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1, cv2.LINE_AA)

        # 1. Render bounding boxes on detected balls (color-coded by ball type)
        for detection in detections:
            x, y, w, h = detection.bbox
            # Color-code by ball type
            if detection.class_id == 2:  # Red
                box_color = (255, 0, 0)
            elif detection.class_id == 1:  # Yellow
                box_color = (255, 255, 0)
            else:  # White
                box_color = (255, 255, 255)
            cv2.rectangle(debug_frame, (x, y), (x + w, y + h), box_color, 2)
            # Label with color name
            label = getattr(detection, 'color_name', '') or f"cls:{detection.class_id}"
            cv2.putText(
                debug_frame, label, (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1, cv2.LINE_AA
            )

        # 2. Render track IDs next to each ball
        for track in tracks:
            if not track.is_active:
                continue
            x, y, w, h = track.bbox
            label = f"ID:{track.track_id}"
            # Position text above the bounding box
            text_x = x
            text_y = y - 8 if y - 8 > 10 else y + h + 16
            cv2.putText(
                debug_frame, label, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
            )

        # 3. Render blue trajectory lines for active tracks
        for track in tracks:
            if not track.is_active or len(track.trajectory) < 2:
                continue
            # Draw polyline through trajectory points
            points = [(int(p[0]), int(p[1])) for p in track.trajectory]
            for i in range(1, len(points)):
                cv2.line(debug_frame, points[i - 1], points[i], (255, 0, 0), 1, cv2.LINE_AA)

        # 4. Render event markers
        for event in events:
            pos = (int(event.position[0]), int(event.position[1]))
            if isinstance(event, PocketEvent):
                # Red circle for pocket events
                cv2.circle(debug_frame, pos, 12, (0, 0, 255), 2)
                cv2.putText(
                    debug_frame, "POCKET", (pos[0] + 14, pos[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA
                )
            elif isinstance(event, PinKnockdownEvent):
                # Magenta circle for pin knockdown events
                cv2.circle(debug_frame, pos, 14, (255, 0, 255), 3)
                cv2.putText(
                    debug_frame, f"PIN! {event.pin_name}", (pos[0] + 16, pos[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA
                )
            elif isinstance(event, CollisionEvent):
                # Yellow circle for collision events
                cv2.circle(debug_frame, pos, 10, (0, 255, 255), 2)
                cv2.putText(
                    debug_frame, "HIT", (pos[0] + 12, pos[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA
                )

        # 5. Draw pin positions on the table (so user can see where pins are expected)
        if self.pin_detector is not None:
            for name, pin in self.pin_detector.pins.items():
                px, py = int(pin.position[0]), int(pin.position[1])
                # Check if pin is knocked down
                from .pin_detect import PinState
                if pin.state == PinState.KNOCKED:
                    # Knocked down pin — red X
                    cv2.drawMarker(debug_frame, (px, py), (255, 50, 50), 
                                   cv2.MARKER_TILTED_CROSS, 14, 2)
                    cv2.putText(debug_frame, "X", (px + 8, py + 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 50, 50), 1, cv2.LINE_AA)
                elif pin.state == PinState.STANDING:
                    # Standing pin — cyan circle with "P"
                    cv2.circle(debug_frame, (px, py), 10, (0, 255, 255), 2)
                    cv2.putText(debug_frame, "P", (px - 4, py + 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)
                else:
                    # Unknown — gray question mark
                    cv2.circle(debug_frame, (px, py), 10, (150, 150, 150), 1)
                    cv2.putText(debug_frame, "?", (px - 4, py + 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)

        # 6. Display stats overlay in top-left corner
        if stats:
            standing = self.pin_detector.standing_count if self.pin_detector else "?"
            knocked = self.pin_detector.knocked_count if self.pin_detector else "?"
            total_pins = len(self.pin_detector.pins) if self.pin_detector else "?"
            overlay_lines = [
                f"Pins: {standing}/{total_pins} standing",
                f"Knocked: {knocked}",
                f"Score P1: {stats.get('pockets', {}).get(1, 0)}",
                f"Score P2: {stats.get('pockets', {}).get(2, 0)}",
                f"Collisions: {stats.get('total_collisions', 0)}",
            ]
            y_offset = 20
            for line in overlay_lines:
                cv2.putText(
                    debug_frame, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
                )
                y_offset += 20

        # 7. Display the annotated frame in the window (convert RGB→BGR for OpenCV)
        cv2.imshow(self.DEBUG_WINDOW_NAME, cv2.cvtColor(debug_frame, cv2.COLOR_RGB2BGR))

        # 8. Handle 'q' key press to quit gracefully
        return (cv2.waitKey(1) & 0xFF) == ord("q")
