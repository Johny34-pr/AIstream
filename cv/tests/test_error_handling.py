"""Integration tests for error handling (Task 16.2).

Tests verify pipeline-level error handling behavior:
1. Pipeline exits with code 1 when model weights file doesn't exist
2. Pipeline handles corrupted/invalid video file gracefully
3. Pipeline continues processing when WebSocket connection fails
4. Error messages include descriptive context (file paths, error types)

Requirements: 19.1, 19.2, 19.3, 15.6
"""

import logging
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from cv.src.config import AppConfig, CameraConfig, ModelConfig, RuntimeConfig, TableConfig


class TestMissingModelWeights:
    """Test pipeline behavior with detector initialization failure (Req 19.1).
    
    Note: The color-based detector doesn't require model weights, so we test
    that the pipeline handles detector initialization failures gracefully
    by mocking the Detector to raise an error.
    """

    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_pipeline_exits_code_1_when_detector_fails(self, mock_cv2, mock_fs, mock_detector):
        """Pipeline exits with code 1 when detector initialization fails."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = RuntimeError("Failed to initialize detector")
        config = AppConfig(runtime=RuntimeConfig(debug=False))

        with pytest.raises(SystemExit) as exc_info:
            Pipeline(config)

        assert exc_info.value.code == 1

    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_error_message_includes_context(self, mock_cv2, mock_fs, mock_detector, caplog):
        """Error message includes context about the failure."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = RuntimeError("Color detection init failed: bad config")
        config = AppConfig(runtime=RuntimeConfig(debug=False))

        with caplog.at_level(logging.ERROR):
            with pytest.raises(SystemExit):
                Pipeline(config)

        assert "Detector" in caplog.text or "detector" in caplog.text.lower()

    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_error_message_indicates_fatal_failure(self, mock_cv2, mock_fs, mock_detector, caplog):
        """Error message clearly indicates this is a fatal error."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = RuntimeError("Cannot initialize")
        config = AppConfig(runtime=RuntimeConfig(debug=False))

        with caplog.at_level(logging.ERROR):
            with pytest.raises(SystemExit):
                Pipeline(config)

        log_text = caplog.text.lower()
        assert "fatal" in log_text or "failed" in log_text


class TestCorruptedVideoFile:
    """Test pipeline behavior with corrupted/invalid video file (Req 19.2)."""

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_pipeline_handles_non_video_file_as_source(
        self, mock_cv2, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline handles a non-video file (e.g., text file) used as source.

        When FrameSource is given a file that isn't a valid video, it should
        raise a RuntimeError when frames() is called. The Pipeline catches
        FrameSource init errors and exits with code 1.
        """
        from cv.src.pipeline.pipeline import Pipeline

        # Simulate FrameSource raising RuntimeError for unsupported format
        # This is what happens when FrameSource.frames() validates the file
        with patch("cv.src.pipeline.pipeline.FrameSource") as mock_frame_source:
            mock_frame_source.side_effect = RuntimeError(
                "Unsupported video format: .txt. "
                "Supported formats: .mp4, .avi, .mov, .mkv, .flv, .wmv, .m4v"
            )

            config = AppConfig(
                camera=CameraConfig(source="/path/to/file.txt"),
                runtime=RuntimeConfig(debug=False),
            )

            # Pipeline catches FrameSource init errors and exits with code 1
            with pytest.raises(SystemExit) as exc_info:
                Pipeline(config)

            assert exc_info.value.code == 1

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_pipeline_handles_corrupted_video_during_run(
        self, mock_cv2, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline skips frames when frame reading fails mid-stream.

        Simulates a corrupted video where some frames cannot be read.
        The pipeline should log warnings and continue processing remaining frames.
        """
        from cv.src.pipeline.pipeline import Pipeline

        # Mock FrameSource to yield some frames then raise on one
        mock_source = MagicMock()

        # Simulate: 2 good frames, then end of stream
        # The detector will fail on frame 2 to simulate corruption-like behavior
        frames = [
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.zeros((480, 640, 3), dtype=np.uint8),
        ]

        with patch("cv.src.pipeline.pipeline.FrameSource") as mock_frame_source:
            mock_frame_source.return_value.frames.return_value = iter(frames)

            # Detector fails on frame 2 (simulating corrupted frame data)
            mock_detector.return_value.detect.side_effect = [
                [],  # Frame 1 OK
                RuntimeError("Failed to process corrupted frame data"),
                [],  # Frame 3 OK
            ]
            mock_tracker.return_value.update.return_value = []
            mock_event_detector.return_value.update.return_value = []
            mock_stats_engine.return_value.update.return_value = {}

            config = AppConfig(runtime=RuntimeConfig(debug=False))
            pipeline = Pipeline(config)
            pipeline.run()

            # Pipeline should have published for frames 1 and 3 (skipped frame 2)
            assert mock_exporter.return_value.publish.call_count == 2
            # Exporter close is always called
            mock_exporter.return_value.close.assert_called_once()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_corrupted_frame_error_logged_with_context(
        self, mock_cv2, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """Error messages for frame failures include frame number and error type."""
        from cv.src.pipeline.pipeline import Pipeline

        frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

        with patch("cv.src.pipeline.pipeline.FrameSource") as mock_frame_source:
            mock_frame_source.return_value.frames.return_value = iter(frames)

            mock_detector.return_value.detect.side_effect = ValueError(
                "Invalid frame dimensions"
            )
            mock_tracker.return_value.update.return_value = []
            mock_event_detector.return_value.update.return_value = []
            mock_stats_engine.return_value.update.return_value = {}

            config = AppConfig(runtime=RuntimeConfig(debug=False))
            pipeline = Pipeline(config)

            with caplog.at_level(logging.WARNING, logger="cv.src.pipeline.pipeline"):
                pipeline.run()

        # Verify error message includes frame number and error description
        assert "frame 1" in caplog.text.lower()
        assert "Invalid frame dimensions" in caplog.text


class TestWebSocketConnectionFailure:
    """Test pipeline behavior with WebSocket connection failure (Req 19.3)."""

    @patch("cv.src.pipeline.pipeline.cv2")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    def test_pipeline_continues_when_websocket_unavailable(
        self, mock_frame_source, mock_detector, mock_cv2
    ):
        """Pipeline continues processing frames when WebSocket connection fails.

        The Exporter should handle WebSocket failures gracefully and the
        pipeline should not crash or stop processing.
        """
        from cv.src.pipeline.pipeline import Pipeline

        # Set up frames
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        mock_frame_source.return_value.frames.return_value = iter(frames)
        mock_detector.return_value.detect.return_value = []

        config = AppConfig(
            runtime=RuntimeConfig(
                publish_url="ws://localhost:99999",  # Invalid port
                debug=False,
            ),
        )

        # Patch WebSocket to fail, but let the rest of the pipeline work
        with patch("cv.src.pipeline.export.websockets.sync.client.connect",
                   side_effect=OSError("Connection refused")):
            pipeline = Pipeline(config)

            # Pipeline should initialize successfully despite WebSocket failure
            assert pipeline.exporter is not None

            # Run the pipeline - it should process all frames without crashing
            pipeline.run()

    @patch("cv.src.pipeline.pipeline.cv2")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    def test_websocket_failure_logged_with_url(
        self, mock_frame_source, mock_detector, mock_cv2, caplog
    ):
        """WebSocket connection failure log includes the target URL."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_frame_source.return_value.frames.return_value = iter([])
        mock_detector.return_value.detect.return_value = []

        target_url = "ws://unreachable-host:8080"
        config = AppConfig(
            runtime=RuntimeConfig(publish_url=target_url, debug=False),
        )

        with caplog.at_level(logging.WARNING):
            with patch("cv.src.pipeline.export.websockets.sync.client.connect",
                       side_effect=OSError("Connection refused")):
                pipeline = Pipeline(config)
                pipeline.run()

        # Verify the warning includes the URL for debugging
        assert target_url in caplog.text

    @patch("cv.src.pipeline.pipeline.cv2")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    def test_pipeline_processes_all_frames_despite_websocket_failure(
        self, mock_frame_source, mock_detector, mock_cv2
    ):
        """All frames are processed even when WebSocket is down.

        Verifies that the pipeline doesn't short-circuit or skip frames
        due to export failures.
        """
        from cv.src.pipeline.pipeline import Pipeline

        frame_count = 5
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(frame_count)]
        mock_frame_source.return_value.frames.return_value = iter(frames)
        mock_detector.return_value.detect.return_value = []

        config = AppConfig(
            runtime=RuntimeConfig(
                publish_url="ws://localhost:99999",
                debug=False,
            ),
        )

        with patch("cv.src.pipeline.export.websockets.sync.client.connect",
                   side_effect=OSError("Connection refused")):
            pipeline = Pipeline(config)

            # Spy on the tracker to count how many times update is called
            with patch.object(pipeline.tracker, "update", return_value=[]) as mock_update:
                with patch.object(pipeline.event_detector, "update", return_value=[]):
                    with patch.object(pipeline.stats_engine, "update", return_value={}):
                        pipeline.run()

            # Tracker should have been called for each frame
            assert mock_update.call_count == frame_count


class TestDescriptiveErrorMessages:
    """Test that error messages include descriptive context (Req 15.6, 19.1-19.3)."""

    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_detector_failure_error_includes_context(self, mock_cv2, mock_fs, mock_detector, caplog):
        """Detector initialization failure includes descriptive error context."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = RuntimeError("Color calibration failed: invalid HSV range")
        config = AppConfig(runtime=RuntimeConfig(debug=False))

        with caplog.at_level(logging.ERROR):
            with pytest.raises(SystemExit):
                Pipeline(config)

        assert "Color calibration failed" in caplog.text or "Detector" in caplog.text

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_frame_error_includes_frame_number(
        self, mock_cv2, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """Frame processing errors include the frame number for debugging."""
        from cv.src.pipeline.pipeline import Pipeline

        frames = [
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.zeros((480, 640, 3), dtype=np.uint8),
        ]

        with patch("cv.src.pipeline.pipeline.FrameSource") as mock_frame_source:
            mock_frame_source.return_value.frames.return_value = iter(frames)

            # Fail on frame 2
            mock_detector.return_value.detect.side_effect = [
                [],
                RuntimeError("CUDA out of memory"),
            ]
            mock_tracker.return_value.update.return_value = []
            mock_event_detector.return_value.update.return_value = []
            mock_stats_engine.return_value.update.return_value = {}

            config = AppConfig(runtime=RuntimeConfig(debug=False))
            pipeline = Pipeline(config)

            with caplog.at_level(logging.WARNING, logger="cv.src.pipeline.pipeline"):
                pipeline.run()

        # Error message should reference frame 2
        assert "frame 2" in caplog.text.lower()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_frame_error_includes_exception_message(
        self, mock_cv2, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """Frame processing errors include the original exception message."""
        from cv.src.pipeline.pipeline import Pipeline

        frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

        with patch("cv.src.pipeline.pipeline.FrameSource") as mock_frame_source:
            mock_frame_source.return_value.frames.return_value = iter(frames)

            error_msg = "Tensor shape mismatch: expected [3,640,640] got [3,480,640]"
            mock_detector.return_value.detect.side_effect = RuntimeError(error_msg)
            mock_tracker.return_value.update.return_value = []
            mock_event_detector.return_value.update.return_value = []
            mock_stats_engine.return_value.update.return_value = {}

            config = AppConfig(runtime=RuntimeConfig(debug=False))
            pipeline = Pipeline(config)

            with caplog.at_level(logging.WARNING, logger="cv.src.pipeline.pipeline"):
                pipeline.run()

        # The original exception message should be preserved in the log
        assert error_msg in caplog.text

    def test_detector_runtime_error_includes_error_type(self, caplog):
        """RuntimeError during detector init includes error context."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig(runtime=RuntimeConfig(debug=False))

        with patch("cv.src.pipeline.pipeline.Detector", side_effect=RuntimeError("HSV range error")):
            with patch("cv.src.pipeline.pipeline.FrameSource"):
                with patch("cv.src.pipeline.pipeline.cv2"):
                    with caplog.at_level(logging.ERROR):
                        with pytest.raises(SystemExit) as exc_info:
                            Pipeline(config)

        assert exc_info.value.code == 1
        log_text = caplog.text.lower()
        assert "failed" in log_text or "error" in log_text
