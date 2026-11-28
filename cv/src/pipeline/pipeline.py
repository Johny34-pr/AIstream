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
        target_fps = float(getattr(self.config.camera, "fps", 60) or 60.0)

        logger.info("Pipeline execution started")

        try:
            for frame in self.source.frames():
                frame_id += 1

                try:
                    # Detect table bounds & surface mask once, then keep as constant
                    table_bounds = self.config.table.bounds
                    table_mask = None
                    if self.table_detector is not None:
                        if not self.table_detector.is_locked:
                            self.table_detector.detect_table(frame)
                        if self.table_detector.bounds is not None:
                            table_bounds = self.table_detector.bounds
                        table_mask = self.table_detector.mask

                    # Restrict ALL components to the detected billiard table area
                    self.detector.table_bounds = table_bounds
                    self.detector.table_mask = table_mask
                    self.tracker.table_bounds = table_bounds
                    self.tracker.restrict_to_table = (self.config.table.game_type == "5pin")
                    self.event_detector.table_bounds = table_bounds
                    self.stats_engine.table_bounds = table_bounds
                    if self.pin_detector is not None:
                        self.pin_detector.table_bounds = table_bounds
                        self.detector.excluded_boxes = [
                            p.bbox for p in self.pin_detector.pins.values()
                            if getattr(p.state, "value", "") == "standing"
                        ]
                    
                    # Detect balls strictly inside the table area (color-based)
                    detections = self.detector.detect(frame)
                    tracks = self.tracker.update(detections)
                    if self.pin_detector is not None and self.pin_detector.pins:
                        # Visual PinDetector is tracking the 5 pins; disable blind proximity fallback
                        self.event_detector.pins = []
                    events = self.event_detector.update(tracks, frame_id=frame_id, 
                                                        timestamp=frame_id / target_fps)
                    
                    # Detect pin state changes (Magyar Bábus Biliárd: 2-3-5-3-2)
                    pin_events = []
                    if self.pin_detector is not None:
                        pin_events = self.pin_detector.update(frame, frame_id=frame_id)
                        # Convert pin knockdown events to scoring events
                        for pe in pin_events:
                            if pe["event_type"] == "pin_knockdown":
                                pin_name = pe["pin_name"]
                                pin_obj = self.pin_detector.pins.get(pin_name)
                                pin_pos = (
                                    pin_obj.position
                                    if pin_obj is not None
                                    else tuple(pe.get("position", (0.0, 0.0)))
                                )
                                pin_val = int(
                                    pe.get("pin_value", pin_obj.value if pin_obj is not None else 2)
                                )
                                pin_col = str(
                                    pe.get("pin_color", pin_obj.color if pin_obj is not None else "white")
                                )
                                closest_track_id = 0
                                active_tracks = [t for t in tracks if getattr(t, "is_active", False)]
                                if active_tracks:
                                    closest = min(
                                        active_tracks,
                                        key=lambda t: (t.position[0] - pin_pos[0]) ** 2
                                        + (t.position[1] - pin_pos[1]) ** 2,
                                    )
                                    closest_track_id = closest.track_id

                                events.append(PinKnockdownEvent(
                                    track_id=closest_track_id,
                                    pin_name=pin_name,
                                    position=pin_pos,
                                    timestamp=frame_id / target_fps,
                                    frame_id=frame_id,
                                    pin_value=pin_val,
                                    pin_color=pin_col,
                                    player=self.event_detector.shot_striker_player,
                                ))
                    
                    stats = self.stats_engine.update(events, tracks=tracks)
                    stats["score"] = {
                        "p1": stats.get("pockets", {}).get(1, 0),
                        "p2": stats.get("pockets", {}).get(2, 0),
                    }
                    stats["striker_player"] = self.event_detector.shot_striker_player
                    stats["cue_ball_color"] = self.event_detector.shot_cue_ball_color
                    stats["shot_active"] = self.event_detector.shot_active
                    if self.pin_detector is not None and self.pin_detector.pins:
                        stats["pins_status"] = {
                            name: {
                                "state": p.state.value,
                                "value": p.value,
                                "color": p.color,
                            }
                            for name, p in self.pin_detector.pins.items()
                        }
                        stats["standing_pins"] = self.pin_detector.standing_count
                        stats["standing_points"] = self.pin_detector.standing_points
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
                val_str = f" (+{event.pin_value}p)" if getattr(event, "pin_value", 0) else ""
                cv2.circle(debug_frame, pos, 14, (255, 0, 255), 3)
                cv2.putText(
                    debug_frame, f"PIN! {event.pin_name}{val_str}", (pos[0] + 16, pos[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA
                )
            elif isinstance(event, CollisionEvent):
                # Yellow circle for collision events (shows KARAMBOL +4p when red ball is hit)
                cv2.circle(debug_frame, pos, 10, (0, 255, 255), 2)
                hit_label = (
                    f"KARAMBOL (+{getattr(event, 'points', 4)}p)"
                    if getattr(event, "is_red_ball_hit", False)
                    else "HIT"
                )
                cv2.putText(
                    debug_frame, hit_label, (pos[0] + 12, pos[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA
                )

        # 5. Draw pin positions on the table (Magyar Bábus Biliárd: 2-3-5-3-2, white/red)
        if self.pin_detector is not None:
            from .pin_detect import PinState
            for name, pin in self.pin_detector.pins.items():
                px, py = int(pin.position[0]), int(pin.position[1])
                pin_val = getattr(pin, "value", 2)
                if pin.state == PinState.KNOCKED:
                    # Knocked down pin — red X with point value
                    cv2.drawMarker(debug_frame, (px, py), (255, 50, 50), 
                                   cv2.MARKER_TILTED_CROSS, 14, 2)
                    cv2.putText(debug_frame, f"X({pin_val})", (px + 8, py + 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 80, 80), 1, cv2.LINE_AA)
                elif pin.state == PinState.STANDING:
                    # Standing pin — red circle for middle red pin (5), ivory/white for outer pins (2, 3)
                    pin_rgb = (255, 60, 60) if getattr(pin, "color", "white") == "red" else (245, 235, 200)
                    cv2.circle(debug_frame, (px, py), 10, pin_rgb, 2)
                    cv2.putText(debug_frame, str(pin_val), (px - 4, py + 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, pin_rgb, 1, cv2.LINE_AA)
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
            carom_pts = stats.get("carom_points", {}).get(1, 0)
            pin_pts = stats.get("pin_points", {}).get(1, 0)
            overlay_lines = [
                f"Pins: {standing}/{total_pins} standing (Knocked: {knocked})",
                f"Score P1: {stats.get('pockets', {}).get(1, 0)} (Fa: {pin_pts}p, Karambol: {carom_pts}p)",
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
