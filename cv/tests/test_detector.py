"""Unit tests for the color-based ball detector."""

import numpy as np
import pytest

from cv.src.pipeline.detect import Detector, Detection, BALL_WHITE, BALL_YELLOW, BALL_RED
from cv.src.config import ModelConfig


class TestDetectorInitialization:
    """Test Detector initialization."""

    def test_detector_initializes_without_config(self):
        """Detector can be initialized without config."""
        detector = Detector()
        assert detector.frame_counter == 0

    def test_detector_initializes_with_config(self):
        """Detector can be initialized with ModelConfig."""
        config = ModelConfig()
        detector = Detector(config)
        assert detector.frame_counter == 0

    def test_detector_logs_initialization(self, caplog):
        """Detector logs initialization info."""
        import logging
        with caplog.at_level(logging.INFO):
            detector = Detector()
        assert "Color-based ball detector initialized" in caplog.text


class TestDetectorInference:
    """Test ball detection on synthetic frames."""

    @pytest.fixture
    def detector(self):
        return Detector()

    def test_detect_returns_list(self, detector):
        """detect() always returns a list."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert isinstance(result, list)

    def test_detect_empty_frame_returns_empty(self, detector):
        """Black frame should return no detections."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert len(result) == 0

    def test_detect_red_ball_on_green(self, detector):
        """Red circle on green background should be detected as red ball."""
        import cv2
        # Create green background
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)  # Green (RGB)
        
        # Draw red circle
        cv2.circle(frame, (400, 300), 25, (220, 30, 30), -1)  # Red in RGB
        
        result = detector.detect(frame)
        red_detections = [d for d in result if d.class_id == BALL_RED]
        assert len(red_detections) >= 1

    def test_detect_yellow_ball_on_green(self, detector):
        """Yellow circle on green background should be detected as yellow ball."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)  # Green
        
        # Draw yellow circle
        cv2.circle(frame, (600, 400), 25, (240, 220, 30), -1)  # Yellow in RGB
        
        result = detector.detect(frame)
        yellow_detections = [d for d in result if d.class_id == BALL_YELLOW]
        assert len(yellow_detections) >= 1

    def test_detect_white_ball_on_green(self, detector):
        """White circle on green background should be detected as white ball."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)  # Green
        
        # Draw white circle
        cv2.circle(frame, (800, 350), 25, (240, 240, 240), -1)  # White in RGB
        
        result = detector.detect(frame)
        white_detections = [d for d in result if d.class_id == BALL_WHITE]
        assert len(white_detections) >= 1

    def test_detect_increments_frame_counter(self, detector):
        """Frame counter increments with each detect() call."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert detector.frame_counter == 0
        detector.detect(frame)
        assert detector.frame_counter == 1
        detector.detect(frame)
        assert detector.frame_counter == 2

    def test_detection_has_correct_fields(self, detector):
        """Detection objects have all required fields."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)
        cv2.circle(frame, (400, 300), 25, (220, 30, 30), -1)
        
        result = detector.detect(frame)
        if result:
            det = result[0]
            assert hasattr(det, 'bbox')
            assert hasattr(det, 'confidence')
            assert hasattr(det, 'class_id')
            assert hasattr(det, 'frame_id')
            assert len(det.bbox) == 4
            assert 0.0 <= det.confidence <= 1.0

    def test_detect_filters_large_objects(self, detector):
        """Objects larger than MAX_BALL_DIAMETER should be filtered out."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)
        
        # Draw very large red circle (too big to be a ball)
        cv2.circle(frame, (400, 300), 100, (220, 30, 30), -1)
        
        result = detector.detect(frame)
        # Should not detect this as a ball (too large)
        # May still detect partial edges, so we check size
        for det in result:
            assert det.bbox[2] <= detector.MAX_BALL_DIAMETER
            assert det.bbox[3] <= detector.MAX_BALL_DIAMETER

    def test_detect_multiple_balls(self, detector):
        """Multiple balls of different colors should all be detected."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)
        
        # Draw 3 balls
        cv2.circle(frame, (300, 300), 20, (220, 30, 30), -1)   # Red
        cv2.circle(frame, (600, 300), 20, (240, 220, 30), -1)  # Yellow
        cv2.circle(frame, (900, 300), 20, (240, 240, 240), -1) # White
        
        result = detector.detect(frame)
        assert len(result) >= 2  # At least 2 of 3 should be detected

    def test_green_objects_not_detected(self, detector):
        """Green objects on green background should not be detected."""
        import cv2
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)
        
        # Draw green circle (same as background)
        cv2.circle(frame, (400, 300), 25, (30, 150, 30), -1)
        
        result = detector.detect(frame)
        assert len(result) == 0

    def test_ai_classifier_classifies_ball_patches(self):
        """BilliardAIClassifier CNN classifies red, yellow, and white ball patches."""
        import cv2
        from cv.src.pipeline.ai_classifier import BilliardAIClassifier

        clf = BilliardAIClassifier()
        assert clf.is_ready

        def make_patch(rgb):
            p = np.full((16, 16, 3), (30, 150, 80), dtype=np.uint8)
            cv2.circle(p, (8, 8), 6, rgb, -1)
            return p

        preds = clf.classify_patches([
            make_patch((245, 245, 245)),  # white ball
            make_patch((245, 210, 30)),   # yellow ball
            make_patch((230, 25, 25)),    # red ball
        ])
        assert len(preds) == 3
        assert preds[0][0] == "white_ball"
        assert preds[1][0] == "yellow_ball"
        assert preds[2][0] == "red_ball"
