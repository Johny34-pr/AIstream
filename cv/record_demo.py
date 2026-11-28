#!/usr/bin/env python3
"""Demo recording script for the AIstream CV pipeline.

Records the pipeline processing a sample video with full debug visualization,
saving the annotated output as an MP4 file. The output includes:
- Green bounding boxes around detected balls
- Track IDs and blue trajectory lines
- Event markers (red for pockets, yellow for collisions)
- Stats overlay (balls on table, shots, collisions)
- Component explanation overlays
- Frame counter and progress bar

Usage:
    python cv/record_demo.py
    python cv/record_demo.py --source path/to/video.mp4
    python cv/record_demo.py --output path/to/output.mp4
    python cv/record_demo.py --max-frames 500

Output:
    data/processed/demo_output.mp4
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path so we can import cv.src modules
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from cv.src.config import load_config, AppConfig, CameraConfig, ModelConfig, RuntimeConfig, TableConfig
from cv.src.pipeline.capture import FrameSource
from cv.src.pipeline.detect import Detector
from cv.src.pipeline.track import Tracker
from cv.src.pipeline.events import EventDetector, PocketEvent, CollisionEvent, PinKnockdownEvent
from cv.src.pipeline.table_detect import TableDetector
from cv.src.pipeline.pin_detect import PinDetector, PinState
from cv.src.pipeline.stats import StatsEngine
from cv.src.pipeline.export import Exporter


# Component explanation messages shown at different phases of the video
COMPONENT_EXPLANATIONS = [
    {
        "start_frame": 0,
        "end_frame": 90,
        "title": "FRAME SOURCE",
        "text": "Video ingestion: reading frames, resizing to 1280x720, RGB conversion",
    },
    {
        "start_frame": 91,
        "end_frame": 180,
        "title": "BALL DETECTOR (YOLOv8)",
        "text": "Running YOLO inference on each frame to detect billiard balls",
    },
    {
        "start_frame": 181,
        "end_frame": 270,
        "title": "BALL TRACKER (Kalman Filter)",
        "text": "Assigning stable IDs using Hungarian algorithm + Kalman prediction",
    },
    {
        "start_frame": 271,
        "end_frame": 360,
        "title": "EVENT DETECTOR",
        "text": "Detecting pocket events (ball exits table) and collisions",
    },
    {
        "start_frame": 361,
        "end_frame": 450,
        "title": "STATS ENGINE",
        "text": "Computing match statistics: ball count, shots, collisions",
    },
    {
        "start_frame": 451,
        "end_frame": 540,
        "title": "EXPORTER",
        "text": "Publishing events and stats as JSON via WebSocket or file",
    },
]


def get_explanation_for_frame(frame_id: int):
    """Get the component explanation overlay for the current frame."""
    for explanation in COMPONENT_EXPLANATIONS:
        if explanation["start_frame"] <= frame_id <= explanation["end_frame"]:
            return explanation
    return None


def draw_progress_bar(frame: np.ndarray, current: int, total: int) -> None:
    """Draw a progress bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_height = 6
    bar_y = h - bar_height - 10
    bar_x_start = 10
    bar_x_end = w - 10
    bar_width = bar_x_end - bar_x_start

    # Background bar (dark gray)
    cv2.rectangle(
        frame,
        (bar_x_start, bar_y),
        (bar_x_end, bar_y + bar_height),
        (60, 60, 60),
        -1,
    )

    # Progress fill (green)
    progress = current / max(total, 1)
    fill_end = bar_x_start + int(bar_width * progress)
    cv2.rectangle(
        frame,
        (bar_x_start, bar_y),
        (fill_end, bar_y + bar_height),
        (0, 200, 0),
        -1,
    )


def draw_frame_counter(frame: np.ndarray, current: int, total: int, fps: float) -> None:
    """Draw frame counter and FPS info in the bottom-right corner."""
    h, w = frame.shape[:2]
    text = f"Frame {current}/{total} | {fps:.1f} FPS"
    cv2.putText(
        frame, text, (w - 300, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA
    )


def draw_explanation_overlay(frame: np.ndarray, explanation: dict) -> None:
    """Draw a component explanation banner at the top of the frame."""
    h, w = frame.shape[:2]
    # Semi-transparent banner background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title in bold yellow
    cv2.putText(
        frame, explanation["title"], (15, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA
    )
    # Description in white
    cv2.putText(
        frame, explanation["text"], (15, 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA
    )


def draw_detections(frame: np.ndarray, detections: list) -> None:
    """Draw green bounding boxes around detected balls."""
    for detection in detections:
        x, y, w, h = detection.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Confidence label
        conf_text = f"{detection.confidence:.2f}"
        cv2.putText(
            frame, conf_text, (x, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA
        )


def draw_tracks(frame: np.ndarray, tracks: list) -> None:
    """Draw track IDs and trajectory lines."""
    for track in tracks:
        if not track.is_active:
            continue

        x, y, w, h = track.bbox
        # Track ID label
        label = f"ID:{track.track_id}"
        text_y = y - 8 if y - 8 > 10 else y + h + 16
        cv2.putText(
            frame, label, (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
        )

        # Blue trajectory line
        if len(track.trajectory) >= 2:
            points = [(int(p[0]), int(p[1])) for p in track.trajectory]
            for i in range(1, len(points)):
                # Fade older points
                alpha = i / len(points)
                color = (int(255 * alpha), int(100 * alpha), 0)
                cv2.line(frame, points[i - 1], points[i], color, 1, cv2.LINE_AA)


def draw_events(frame: np.ndarray, events: list) -> None:
    """Draw event markers on the frame."""
    for event in events:
        pos = (int(event.position[0]), int(event.position[1]))
        if isinstance(event, PocketEvent):
            cv2.circle(frame, pos, 14, (0, 0, 255), 3)
            cv2.putText(
                frame, "POCKET", (pos[0] + 16, pos[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA
            )
        elif isinstance(event, PinKnockdownEvent):
            val_str = f" (+{event.pin_value}p)" if getattr(event, "pin_value", 0) else ""
            cv2.circle(frame, pos, 14, (255, 0, 255), 3)
            cv2.putText(
                frame, f"PIN! {event.pin_name}{val_str}", (pos[0] + 16, pos[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2, cv2.LINE_AA
            )
        elif isinstance(event, CollisionEvent):
            cv2.circle(frame, pos, 12, (0, 255, 255), 2)
            hit_label = (
                f"KARAMBOL (+{getattr(event, 'points', 4)}p)"
                if getattr(event, "is_red_ball_hit", False)
                else "HIT"
            )
            cv2.putText(
                frame, hit_label, (pos[0] + 14, pos[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA
            )


def draw_pins(frame: np.ndarray, pin_detector: PinDetector) -> None:
    """Draw the 5 Hungarian billiard pins (2-3-5-3-2, white/red) on the frame."""
    if pin_detector is None:
        return
    for name, pin in pin_detector.pins.items():
        px, py = int(pin.position[0]), int(pin.position[1])
        pin_val = getattr(pin, "value", 2)
        if pin.state == PinState.KNOCKED:
            cv2.drawMarker(frame, (px, py), (255, 50, 50), cv2.MARKER_TILTED_CROSS, 14, 2)
            cv2.putText(
                frame, f"X({pin_val})", (px + 8, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 80, 80), 1, cv2.LINE_AA
            )
        elif pin.state == PinState.STANDING:
            pin_rgb = (255, 60, 60) if getattr(pin, "color", "white") == "red" else (245, 235, 200)
            cv2.circle(frame, (px, py), 10, pin_rgb, 2)
            cv2.putText(
                frame, str(pin_val), (px - 4, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, pin_rgb, 1, cv2.LINE_AA
            )


def draw_stats_overlay(frame: np.ndarray, stats: dict, pin_detector: PinDetector = None) -> None:
    """Draw stats overlay in the top-left corner."""
    if not stats:
        return

    # Semi-transparent background for stats
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 55), (250, 165), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    standing = pin_detector.standing_count if pin_detector else "?"
    total_pins = len(pin_detector.pins) if pin_detector else "?"
    total_score = stats.get("pockets", {}).get(1, 0)
    pin_pts = stats.get("pin_points", {}).get(1, 0)
    carom_pts = stats.get("carom_points", {}).get(1, 0)
    lines = [
        f"Pins standing: {standing}/{total_pins} (2-3-5-3-2)",
        f"Score: {total_score}p (Fa: {pin_pts}p, Karambol: {carom_pts}p)",
        f"Shots taken: {stats.get('shots_taken', 0)}",
        f"Collisions: {stats.get('total_collisions', 0)}",
    ]

    y_offset = 75
    for line in lines:
        cv2.putText(
            frame, line, (12, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        y_offset += 20


def draw_pipeline_label(frame: np.ndarray) -> None:
    """Draw the AIstream pipeline label in the top-right corner."""
    h, w = frame.shape[:2]
    label = "AIstream CV Pipeline - Demo"
    cv2.putText(
        frame, label, (w - 290, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA
    )


def main() -> None:
    """Main entry point for demo recording."""
    parser = argparse.ArgumentParser(
        description="Record AIstream CV pipeline demo with debug visualization"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Video file path (default: uses config.yaml source)"
    )
    parser.add_argument(
        "--output",
        default="data/processed/demo_output.mp4",
        help="Output MP4 file path (default: data/processed/demo_output.mp4)"
    )
    parser.add_argument(
        "--config",
        default="cv/config.yaml",
        help="Path to pipeline config YAML (default: cv/config.yaml)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (default: all)"
    )
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger("demo_recorder")

    print("=" * 60)
    print("  AIstream CV Pipeline - Demo Recording")
    print("=" * 60)
    print()

    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        print(f"[ERROR] Could not load configuration: {e}")
        print("  Make sure cv/config.yaml exists or provide --config path")
        sys.exit(1)

    # Override source if provided
    if args.source:
        config.camera.source = args.source

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Source video : {config.camera.source}")
    print(f"  Output file  : {args.output}")
    print(f"  Resolution   : {config.camera.width}x{config.camera.height}")
    print(f"  Model weights: {config.model.weights_path}")
    print()

    # Initialize pipeline components
    print("[1/6] Initializing Frame Source...")
    try:
        source = FrameSource(config.camera)
    except Exception as e:
        print(f"  [FAIL] Could not initialize frame source: {e}")
        sys.exit(1)

    print("[2/6] Initializing Ball Detector (YOLO)...")
    try:
        detector = Detector(config.model)
    except FileNotFoundError as e:
        print(f"  [FAIL] Model weights not found: {e}")
        print("  Place your YOLO weights at:", config.model.weights_path)
        sys.exit(1)
    except Exception as e:
        print(f"  [FAIL] Could not initialize detector: {e}")
        sys.exit(1)

    print("[3/6] Initializing Ball Tracker...")
    tracker = Tracker()
    table_detector = TableDetector(config.model)
    pin_detector = PinDetector(table_bounds=config.table.bounds)

    print("[4/6] Initializing Event Detector...")
    table_config = {
        "bounds": config.table.bounds,
        "pockets": config.table.pockets,
        "pins": config.table.pins,
        "game_type": config.table.game_type,
        "collision_threshold": config.table.collision_threshold,
    }
    event_detector = EventDetector(table_bounds=table_config)

    print("[5/6] Initializing Stats Engine & WebSocket Exporter...")
    stats_engine = StatsEngine(output_dir=config.runtime.output_dir)
    exporter = Exporter(config.runtime)

    print("[6/6] Setting up video writer...")

    # Get total frame count for progress
    cap = cv2.VideoCapture(config.camera.source)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    if args.max_frames and args.max_frames < total_frames:
        total_frames = args.max_frames

    # Initialize VideoWriter with H.264 codec (mp4v fallback)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        source_fps,
        (config.camera.width, config.camera.height),
    )

    if not writer.isOpened():
        print(f"  [FAIL] Could not open video writer for: {args.output}")
        sys.exit(1)

    print()
    print(f"  Recording {total_frames} frames at {source_fps:.1f} FPS...")
    print(f"  Estimated duration: {total_frames / source_fps:.1f}s")
    print()

    # Process frames
    frame_id = 0
    events_total = 0
    start_time = time.time()

    try:
        for frame in source.frames():
            frame_id += 1

            if args.max_frames and frame_id > args.max_frames:
                break

            # Run pipeline stages (strictly within the constant detected billiard table area)
            try:
                if not table_detector.is_locked:
                    table_detector.detect_table(frame)
                tb = table_detector.bounds or config.table.bounds
                tmask = table_detector.mask
                detector.table_bounds = tb
                detector.table_mask = tmask
                detector.excluded_boxes = [
                    p.bbox for p in pin_detector.pins.values()
                    if getattr(p.state, "value", "") == "standing"
                ]
                tracker.table_bounds = tb
                tracker.restrict_to_table = (config.table.game_type == "5pin")
                event_detector.table_bounds = tb
                stats_engine.table_bounds = tb
                pin_detector.table_bounds = tb

                detections = detector.detect(frame)
                tracks = tracker.update(detections)
                if pin_detector.pins:
                    event_detector.pins = []
                events = event_detector.update(tracks, frame_id=frame_id, timestamp=frame_id / source_fps)

                pin_events = pin_detector.update(frame, frame_id=frame_id)
                for pe in pin_events:
                    if pe["event_type"] == "pin_knockdown":
                        pname = pe["pin_name"]
                        pobj = pin_detector.pins.get(pname)
                        ppos = pobj.position if pobj is not None else tuple(pe.get("position", (0.0, 0.0)))
                        events.append(PinKnockdownEvent(
                            track_id=0,
                            pin_name=pname,
                            position=ppos,
                            timestamp=frame_id / source_fps,
                            frame_id=frame_id,
                            pin_value=int(pe.get("pin_value", 2)),
                            pin_color=str(pe.get("pin_color", "white")),
                            player=event_detector.shot_striker_player,
                        ))

                stats = stats_engine.update(events, tracks=tracks)
                stats["score"] = {
                    "p1": stats.get("pockets", {}).get(1, 0),
                    "p2": stats.get("pockets", {}).get(2, 0),
                }
                stats["striker_player"] = event_detector.shot_striker_player
                stats["cue_ball_color"] = event_detector.shot_cue_ball_color
                stats["shot_active"] = event_detector.shot_active
                if pin_detector.pins:
                    stats["pins_status"] = {
                        name: {
                            "state": p.state.value,
                            "value": p.value,
                            "color": p.color,
                        }
                        for name, p in pin_detector.pins.items()
                    }
                    stats["standing_pins"] = pin_detector.standing_count
                    stats["standing_points"] = pin_detector.standing_points
                exporter.publish({"events": events, "stats": stats, "frame_id": frame_id})
                events_total += len(events)
            except Exception as e:
                logger.warning(f"Error processing frame {frame_id}: {e}")
                # Write the raw frame on error
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                continue

            # Build annotated frame
            annotated = frame.copy()

            # Draw pipeline label
            draw_pipeline_label(annotated)

            # Draw component explanation overlay (cycles through components)
            explanation = get_explanation_for_frame(frame_id % 600)
            if explanation:
                draw_explanation_overlay(annotated, explanation)

            # Draw detections, tracks, pins, events, stats
            draw_detections(annotated, detections)
            draw_tracks(annotated, tracks)
            draw_pins(annotated, pin_detector)
            draw_events(annotated, events)
            draw_stats_overlay(annotated, stats, pin_detector)

            # Draw progress bar and frame counter
            elapsed = time.time() - start_time
            current_fps = frame_id / elapsed if elapsed > 0 else 0
            draw_progress_bar(annotated, frame_id, total_frames)
            draw_frame_counter(annotated, frame_id, total_frames, current_fps)

            # Write annotated frame (convert RGB to BGR for OpenCV VideoWriter)
            writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

            # Print progress every 100 frames
            if frame_id % 100 == 0:
                pct = (frame_id / total_frames) * 100
                print(
                    f"  [{pct:5.1f}%] Frame {frame_id}/{total_frames} "
                    f"| {current_fps:.1f} FPS | Events: {events_total}"
                )

    except KeyboardInterrupt:
        print("\n  [INTERRUPTED] Recording stopped by user.")

    finally:
        writer.release()
        exporter.close()
        elapsed = time.time() - start_time

    print()
    print("=" * 60)
    print("  Recording Complete!")
    print("=" * 60)
    print(f"  Frames processed : {frame_id}")
    print(f"  Total events     : {events_total}")
    print(f"  Processing time  : {elapsed:.1f}s")
    print(f"  Average FPS      : {frame_id / elapsed:.1f}" if elapsed > 0 else "")
    print(f"  Output saved to  : {output_path.resolve()}")
    print()
    print("  To play the demo video:")
    print(f"    ffplay {args.output}")
    print("  Or open it with any video player (VLC, Windows Media Player, etc.)")
    print()


if __name__ == "__main__":
    main()
