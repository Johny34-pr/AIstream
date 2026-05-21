"""Performance benchmark test for the CV pipeline (Task 18.4).

Runs the pipeline on the sample video and measures:
- Average frame processing time
- Throughput (FPS)
- Total processing time

Asserts performance targets based on available hardware:
- GPU: avg_frame_time < 500ms, FPS >= 20
- CPU: avg_frame_time < 1000ms, FPS >= 10

Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 17.5
"""

import sys
import time
from pathlib import Path

import pytest

# Paths relative to the cv/ directory
SAMPLE_VIDEO = Path(__file__).parent.parent.parent / "data" / "samples" / "2025-03-29 20-06-31.mp4"
MODEL_WEIGHTS = Path(__file__).parent.parent / "yolov8n.pt"

# Skip if video or model file doesn't exist
skip_no_video = pytest.mark.skipif(
    not SAMPLE_VIDEO.exists(),
    reason=f"Sample video not found: {SAMPLE_VIDEO}"
)
skip_no_model = pytest.mark.skipif(
    not MODEL_WEIGHTS.exists(),
    reason=f"YOLO model weights not found: {MODEL_WEIGHTS}"
)

try:
    import cv2
    import numpy as np
    import torch
    from src.config import CameraConfig, ModelConfig
    from src.pipeline.capture import FrameSource
    from src.pipeline.detect import Detector
    from src.pipeline.track import Tracker
    from src.pipeline.events import EventDetector
    from src.pipeline.stats import StatsEngine
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False

skip_no_deps = pytest.mark.skipif(
    not HAS_DEPENDENCIES,
    reason="Required dependencies (cv2, numpy, torch, ultralytics) not available"
)

MAX_FRAMES = 100  # Limit to 100 frames for reasonable test time


@pytest.mark.integration
@pytest.mark.benchmark
@skip_no_video
@skip_no_model
@skip_no_deps
def test_pipeline_performance_benchmark():
    """Run pipeline on sample video and assert performance targets.

    Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.5, 17.5

    Measures per-frame processing time across detection, tracking,
    event detection, and stats computation. Asserts latency and
    throughput targets based on whether GPU or CPU is used.
    """
    # Determine device
    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"

    print(f"\n{'='*60}")
    print(f"Performance Benchmark - Device: {device.upper()}")
    if gpu_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}")

    # Initialize pipeline components
    camera_config = CameraConfig(
        source=str(SAMPLE_VIDEO),
        width=1280,
        height=720,
        fps=30
    )
    model_config = ModelConfig(
        weights_path=str(MODEL_WEIGHTS),
        conf_threshold=0.4,
        iou_threshold=0.5,
        device=device
    )

    frame_source = FrameSource(camera_config)
    detector = Detector(model_config)
    tracker = Tracker()
    event_detector = EventDetector()
    stats_engine = StatsEngine()

    # Process frames and measure timing
    frame_times = []
    total_start = time.perf_counter()

    for frame_idx, frame in enumerate(frame_source.frames()):
        if frame_idx >= MAX_FRAMES:
            break

        frame_start = time.perf_counter()

        # Run full pipeline on frame
        detections = detector.detect(frame)
        tracks = tracker.update(detections)
        events = event_detector.update(tracks, frame_id=frame_idx, timestamp=frame_idx / 30.0)
        stats_engine.update(events, tracks=tracks)

        frame_end = time.perf_counter()
        frame_times.append(frame_end - frame_start)

    total_time = time.perf_counter() - total_start
    frames_processed = len(frame_times)

    assert frames_processed > 0, "No frames were processed"

    # Compute metrics
    avg_frame_time = sum(frame_times) / frames_processed
    throughput_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
    min_frame_time = min(frame_times)
    max_frame_time = max(frame_times)

    # Print performance metrics
    print(f"\nResults ({frames_processed} frames processed):")
    print(f"  Total time:       {total_time:.2f}s")
    print(f"  Avg frame time:   {avg_frame_time * 1000:.1f}ms")
    print(f"  Min frame time:   {min_frame_time * 1000:.1f}ms")
    print(f"  Max frame time:   {max_frame_time * 1000:.1f}ms")
    print(f"  Throughput:       {throughput_fps:.1f} FPS")
    print(f"{'='*60}\n")

    # Assert performance targets based on hardware
    if gpu_available:
        assert avg_frame_time < 0.5, (
            f"GPU latency {avg_frame_time * 1000:.1f}ms exceeds 500ms target"
        )
        assert throughput_fps >= 20, (
            f"GPU throughput {throughput_fps:.1f} FPS below 20 FPS target"
        )
    else:
        assert avg_frame_time < 1.0, (
            f"CPU latency {avg_frame_time * 1000:.1f}ms exceeds 1000ms target"
        )
        assert throughput_fps >= 10, (
            f"CPU throughput {throughput_fps:.1f} FPS below 10 FPS target"
        )
