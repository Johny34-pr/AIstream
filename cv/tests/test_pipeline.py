"""Unit tests for Pipeline Orchestrator (Tasks 14.1, 14.2, 14.4).

Tests verify:
- Pipeline accepts AppConfig and initializes all 6 components
- Debug visualization window is created when debug mode is enabled
- Error handling for component initialization failures
- output_dir is passed to StatsEngine
- Error handling in execution loop
- Debug mode toggle
- Graceful shutdown
- Debug visualization rendering (_render_debug)
"""

import logging
from unittest.mock import patch, MagicMock

import pytest

from cv.src.config import AppConfig, CameraConfig, ModelConfig, RuntimeConfig, TableConfig


class TestPipelineInit:
    """Tests for Pipeline.__init__ component initialization."""

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_initializes_all_six_components(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline initializes all 6 components from AppConfig."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig()
        pipeline = Pipeline(config)

        # Verify all 6 components are initialized
        mock_frame_source.assert_called_once_with(config.camera)
        mock_detector.assert_called_once_with(config.model)
        mock_tracker.assert_called_once()
        mock_event_detector.assert_called_once()
        mock_stats_engine.assert_called_once_with(output_dir=config.runtime.output_dir)
        mock_exporter.assert_called_once_with(config.runtime)

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_passes_table_config_to_event_detector(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """EventDetector receives table bounds, pockets, and collision_threshold."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig()
        pipeline = Pipeline(config)

        call_kwargs = mock_event_detector.call_args[1]
        table_config = call_kwargs["table_bounds"]
        assert "bounds" in table_config
        assert "pockets" in table_config
        assert "collision_threshold" in table_config
        assert table_config["bounds"] == config.table.bounds
        assert table_config["pockets"] == config.table.pockets
        assert table_config["collision_threshold"] == config.table.collision_threshold

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_passes_output_dir_to_stats_engine(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """StatsEngine receives output_dir from RuntimeConfig."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig(runtime=RuntimeConfig(output_dir="custom/output"))
        pipeline = Pipeline(config)

        mock_stats_engine.assert_called_once_with(output_dir="custom/output")

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_debug_mode_creates_named_window(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Debug mode creates a cv2.namedWindow for visualization."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        mock_cv2.namedWindow.assert_called_once_with(
            Pipeline.DEBUG_WINDOW_NAME, mock_cv2.WINDOW_AUTOSIZE
        )

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_no_debug_window_when_debug_disabled(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """No visualization window is created when debug mode is disabled."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)

        mock_cv2.namedWindow.assert_not_called()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_detector_file_not_found_exits(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline exits with code 1 when model weights file is not found."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = FileNotFoundError("Model weights not found")
        config = AppConfig()

        with pytest.raises(SystemExit) as exc_info:
            Pipeline(config)

        assert exc_info.value.code == 1

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_detector_runtime_error_exits(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline exits with code 1 when model fails to load."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_detector.side_effect = RuntimeError("CUDA out of memory")
        config = AppConfig()

        with pytest.raises(SystemExit) as exc_info:
            Pipeline(config)

        assert exc_info.value.code == 1

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_frame_source_failure_exits(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline exits with code 1 when FrameSource initialization fails."""
        from cv.src.pipeline.pipeline import Pipeline

        mock_frame_source.side_effect = Exception("Cannot open video device")
        config = AppConfig()

        with pytest.raises(SystemExit) as exc_info:
            Pipeline(config)

        assert exc_info.value.code == 1

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_initialization_logs_messages(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """Pipeline logs initialization start and completion messages."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig()
        with caplog.at_level(logging.INFO, logger="cv.src.pipeline.pipeline"):
            pipeline = Pipeline(config)

        log_messages = caplog.text
        assert "Pipeline initialization started" in log_messages
        assert "Pipeline initialization completed" in log_messages

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_stores_config_reference(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """Pipeline stores the AppConfig reference for later use."""
        from cv.src.pipeline.pipeline import Pipeline

        config = AppConfig()
        pipeline = Pipeline(config)

        assert pipeline.config is config


class TestPipelineRun:
    """Tests for Pipeline.run() execution loop (Task 14.2).

    Tests verify:
    - Normal frame processing loop
    - Error handling for individual frame failures (log and skip)
    - Graceful shutdown with exporter.close() always called
    - KeyboardInterrupt handling
    - Progress logging
    - Summary statistics on exit
    """

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_processes_frames_and_calls_exporter_close(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() processes frames and calls exporter.close() on completion."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        # Set up mock frame source to yield 3 frames
        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)
        ])

        # Set up mock components
        mock_detector.return_value.detect.return_value = []
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)
        pipeline.run()

        # Verify exporter.close() was called
        mock_exporter.return_value.close.assert_called_once()

        # Verify publish was called for each frame
        assert mock_exporter.return_value.publish.call_count == 3

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_skips_frame_on_detector_error(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() logs warning and skips frame when detector raises an error."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        # Set up mock frame source to yield 3 frames
        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)
        ])

        # Detector fails on second frame
        mock_detector.return_value.detect.side_effect = [
            [],
            RuntimeError("CUDA error"),
            [],
        ]
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)
        pipeline.run()

        # Publish should be called only for frames 1 and 3 (frame 2 errored)
        assert mock_exporter.return_value.publish.call_count == 2
        # Exporter close is still called
        mock_exporter.return_value.close.assert_called_once()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_handles_keyboard_interrupt_gracefully(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() handles KeyboardInterrupt and still calls exporter.close()."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        # Frame source raises KeyboardInterrupt on second iteration
        def frames_with_interrupt():
            yield np.zeros((480, 640, 3), dtype=np.uint8)
            raise KeyboardInterrupt()

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = frames_with_interrupt()

        mock_detector.return_value.detect.return_value = []
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)

        # Should not raise - KeyboardInterrupt is handled gracefully
        pipeline.run()

        # Exporter close is still called despite interrupt
        mock_exporter.return_value.close.assert_called_once()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_logs_start_and_finish(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """run() logs pipeline start and finish with summary statistics."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(2)
        ])

        mock_detector.return_value.detect.return_value = []
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)

        with caplog.at_level(logging.INFO, logger="cv.src.pipeline.pipeline"):
            pipeline.run()

        log_messages = caplog.text
        assert "Pipeline execution started" in log_messages
        assert "Pipeline execution finished" in log_messages
        assert "2 frames processed" in log_messages

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_logs_warning_on_frame_error(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter, caplog
    ):
        """run() logs a warning when a frame processing error occurs."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8)
        ])

        mock_detector.return_value.detect.side_effect = ValueError("bad frame")
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)

        with caplog.at_level(logging.WARNING, logger="cv.src.pipeline.pipeline"):
            pipeline.run()

        assert "Error processing frame 1, skipping" in caplog.text

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_destroys_windows_in_debug_mode(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() calls cv2.destroyAllWindows() in debug mode on exit."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([])

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)
        pipeline.run()

        mock_cv2.destroyAllWindows.assert_called_once()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_does_not_destroy_windows_when_debug_disabled(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() does not call cv2.destroyAllWindows() when debug is off."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([])

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)
        pipeline.run()

        mock_cv2.destroyAllWindows.assert_not_called()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_continues_after_multiple_frame_errors(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() continues processing after multiple consecutive frame errors."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)
        ])

        # Frames 1, 2, 3 fail; frames 4, 5 succeed
        mock_detector.return_value.detect.side_effect = [
            RuntimeError("error 1"),
            RuntimeError("error 2"),
            RuntimeError("error 3"),
            [],
            [],
        ]
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        config = AppConfig(runtime=RuntimeConfig(debug=False))
        pipeline = Pipeline(config)
        pipeline.run()

        # Only frames 4 and 5 should have published
        assert mock_exporter.return_value.publish.call_count == 2
        mock_exporter.return_value.close.assert_called_once()


class TestPipelineRenderDebug:
    """Tests for Pipeline._render_debug() visualization (Task 14.4).

    Tests verify:
    - Debug frame rendering draws bounding boxes, track IDs, trajectories
    - Event markers are rendered for pocket and collision events
    - Stats overlay is displayed
    - 'q' key press returns True to signal quit
    - Non-'q' key press returns False to continue
    """

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_returns_false_on_non_quit_key(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug returns False when a non-'q' key is pressed."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_cv2.waitKey.return_value = ord("a")  # Not 'q'

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = pipeline._render_debug(frame, [], [], [], {})

        assert result is False
        mock_cv2.imshow.assert_called_once()

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_returns_true_on_q_key(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug returns True when 'q' key is pressed."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_cv2.waitKey.return_value = ord("q")

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = pipeline._render_debug(frame, [], [], [], {})

        assert result is True

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_draws_detection_bboxes(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug draws green rectangles for each detection."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_cv2.waitKey.return_value = 0

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create mock detection with bbox and class_id
        mock_detection = MagicMock()
        mock_detection.bbox = (100, 200, 30, 30)
        mock_detection.class_id = 2  # Red ball
        mock_detection.color_name = "red"

        pipeline._render_debug(frame, [mock_detection], [], [], {})

        # Verify rectangle was drawn (color-coded by ball type)
        mock_cv2.rectangle.assert_called_once()
        call_args = mock_cv2.rectangle.call_args[0]
        assert call_args[1] == (100, 200)  # top-left
        assert call_args[2] == (130, 230)  # bottom-right

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_draws_track_ids(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug draws track ID labels for active tracks."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_cv2.waitKey.return_value = 0

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create mock active track
        mock_track = MagicMock()
        mock_track.is_active = True
        mock_track.bbox = (50, 60, 20, 20)
        mock_track.track_id = 7
        mock_track.trajectory = [(55, 65)]  # Less than 2 points, no trajectory line

        pipeline._render_debug(frame, [], [mock_track], [], {})

        # Verify putText was called with track ID label
        put_text_calls = mock_cv2.putText.call_args_list
        assert any("ID:7" in str(call) for call in put_text_calls)

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_draws_stats_overlay(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug draws stats overlay when stats dict is non-empty."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        mock_cv2.waitKey.return_value = 0

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        stats = {"balls_on_table": 12, "shots_taken": 5, "total_collisions": 3}

        pipeline._render_debug(frame, [], [], [], stats)

        # Verify putText was called with stats info
        put_text_calls = mock_cv2.putText.call_args_list
        text_args = [str(call) for call in put_text_calls]
        # Stats overlay now shows pins and scores
        assert any("Pins" in t for t in text_args) or any("Score" in t for t in text_args)
        assert any("Collisions: 3" in t for t in text_args)

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_draws_pocket_event_marker(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug draws red circle and 'POCKET' label for pocket events."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline
        from cv.src.pipeline.events import PocketEvent

        mock_cv2.waitKey.return_value = 0

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create a PocketEvent
        pocket_event = MagicMock(spec=PocketEvent)
        pocket_event.position = (300, 200)

        pipeline._render_debug(frame, [], [], [pocket_event], {})

        # Verify red circle was drawn
        mock_cv2.circle.assert_called_once()
        circle_call = mock_cv2.circle.call_args
        assert circle_call[0][2] == 12  # radius
        assert circle_call[0][3] == (0, 0, 255)  # red color

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_render_debug_draws_collision_event_marker(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """_render_debug draws yellow circle and 'HIT' label for collision events."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline
        from cv.src.pipeline.events import CollisionEvent

        mock_cv2.waitKey.return_value = 0

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create a CollisionEvent
        collision_event = MagicMock(spec=CollisionEvent)
        collision_event.position = (150, 100)

        pipeline._render_debug(frame, [], [], [collision_event], {})

        # Verify yellow circle was drawn
        mock_cv2.circle.assert_called_once()
        circle_call = mock_cv2.circle.call_args
        assert circle_call[0][2] == 10  # radius
        assert circle_call[0][3] == (0, 255, 255)  # yellow color

    @patch("cv.src.pipeline.pipeline.Exporter")
    @patch("cv.src.pipeline.pipeline.StatsEngine")
    @patch("cv.src.pipeline.pipeline.EventDetector")
    @patch("cv.src.pipeline.pipeline.Tracker")
    @patch("cv.src.pipeline.pipeline.Detector")
    @patch("cv.src.pipeline.pipeline.FrameSource")
    @patch("cv.src.pipeline.pipeline.cv2")
    def test_run_quits_on_q_key_in_debug_mode(
        self, mock_cv2, mock_frame_source, mock_detector, mock_tracker,
        mock_event_detector, mock_stats_engine, mock_exporter
    ):
        """run() stops processing when 'q' is pressed in debug mode."""
        import numpy as np
        from cv.src.pipeline.pipeline import Pipeline

        # Provide many frames but expect early exit on 'q'
        mock_source_instance = mock_frame_source.return_value
        mock_source_instance.frames.return_value = iter([
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(10)
        ])

        mock_detector.return_value.detect.return_value = []
        mock_tracker.return_value.update.return_value = []
        mock_event_detector.return_value.update.return_value = []
        mock_stats_engine.return_value.update.return_value = {}

        # 'q' key pressed on first frame
        mock_cv2.waitKey.return_value = ord("q")

        config = AppConfig(runtime=RuntimeConfig(debug=True))
        pipeline = Pipeline(config)
        pipeline.run()

        # Should have only processed 1 frame before quitting
        assert mock_exporter.return_value.publish.call_count == 1
        mock_exporter.return_value.close.assert_called_once()
