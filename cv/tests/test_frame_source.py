"""Unit tests for FrameSource class."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest

from cv.src.config import CameraConfig
from cv.src.pipeline.capture import FrameSource


class TestFrameSourceInitialization:
    """Test FrameSource initialization."""
    
    def test_init_with_config(self):
        """Verify FrameSource initializes with CameraConfig."""
        config = CameraConfig(source="test.mp4", width=640, height=480, fps=30)
        source = FrameSource(config)
        
        assert source.config == config
        assert source.config.source == "test.mp4"
        assert source.config.width == 640
        assert source.config.height == 480
        assert source.config.fps == 30


class TestSourceParsing:
    """Test source string parsing."""
    
    def test_parse_source_integer(self):
        """Verify integer source is returned as-is."""
        config = CameraConfig(source="0")
        source = FrameSource(config)
        
        result = source._parse_source(0)
        assert result == 0
        assert isinstance(result, int)
    
    def test_parse_source_digit_string(self):
        """Verify digit string is converted to integer."""
        config = CameraConfig(source="0")
        source = FrameSource(config)
        
        result = source._parse_source("0")
        assert result == 0
        assert isinstance(result, int)
    
    def test_parse_source_file_path(self):
        """Verify file path string is returned as-is."""
        config = CameraConfig(source="test.mp4")
        source = FrameSource(config)
        
        result = source._parse_source("test.mp4")
        assert result == "test.mp4"
        assert isinstance(result, str)


class TestVideoFileValidation:
    """Test video file validation."""
    
    def test_validate_nonexistent_file_raises_error(self):
        """Verify error is raised for non-existent video file."""
        config = CameraConfig(source="nonexistent.mp4")
        source = FrameSource(config)
        
        with pytest.raises(RuntimeError, match="Video file does not exist"):
            source._validate_video_file("nonexistent.mp4")
    
    def test_validate_unsupported_format_raises_error(self):
        """Verify error is raised for unsupported video format."""
        # Create temporary file with unsupported extension
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            temp_path = f.name
        
        try:
            config = CameraConfig(source=temp_path)
            source = FrameSource(config)
            
            with pytest.raises(RuntimeError, match="Unsupported video format"):
                source._validate_video_file(temp_path)
        finally:
            Path(temp_path).unlink()
    
    def test_validate_supported_formats(self):
        """Verify supported video formats pass validation."""
        supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v']
        
        for fmt in supported_formats:
            # Create temporary file with supported extension
            with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as f:
                temp_path = f.name
            
            try:
                config = CameraConfig(source=temp_path)
                source = FrameSource(config)
                
                # Should not raise error
                source._validate_video_file(temp_path)
            finally:
                Path(temp_path).unlink()


class TestFramePreprocessing:
    """Test frame preprocessing functionality."""
    
    def test_preprocess_frame_color_conversion(self):
        """Verify frame is converted from BGR to RGB."""
        config = CameraConfig()
        source = FrameSource(config)
        
        # Create test frame in BGR (OpenCV default)
        bgr_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr_frame[:, :, 0] = 255  # Blue channel
        
        # Preprocess frame
        target_size = (100, 100)
        rgb_frame = source._preprocess_frame(bgr_frame, target_size)
        
        # Verify color conversion (blue in BGR becomes red in RGB)
        assert rgb_frame.shape == (100, 100, 3)
        assert rgb_frame[0, 0, 2] == 255  # Red channel in RGB
        assert rgb_frame[0, 0, 0] == 0    # Blue channel in RGB
    
    def test_preprocess_frame_resize_letterbox(self):
        """Verify frame is resized with letterboxing (aspect ratio preserved)."""
        config = CameraConfig(preprocessing_mode='letterbox')
        source = FrameSource(config)
        
        # Create test frame with different aspect ratio than target
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Preprocess with target size
        target_size = (320, 320)  # Square target
        processed = source._preprocess_frame(frame, target_size)
        
        # Verify output size matches target
        assert processed.shape == (320, 320, 3)
    
    def test_preprocess_frame_resize_crop(self):
        """Verify frame is resized with cropping (fills target size)."""
        config = CameraConfig(preprocessing_mode='crop')
        source = FrameSource(config)
        
        # Create test frame with different aspect ratio than target
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Preprocess with target size
        target_size = (320, 320)  # Square target
        processed = source._preprocess_frame(frame, target_size)
        
        # Verify output size matches target
        assert processed.shape == (320, 320, 3)
    
    def test_preprocess_frame_aspect_ratio_preservation_letterbox(self):
        """Verify aspect ratio is preserved with letterbox mode."""
        config = CameraConfig(preprocessing_mode='letterbox')
        source = FrameSource(config)
        
        # Create wide frame (16:9 aspect ratio)
        frame = np.ones((480, 854, 3), dtype=np.uint8) * 128
        
        # Target is 4:3 aspect ratio
        target_size = (640, 480)
        processed = source._preprocess_frame(frame, target_size)
        
        # Verify output size
        assert processed.shape == (480, 640, 3)
        
        # Verify letterboxing (black bars on top/bottom)
        # The image should have black bars, check top row
        assert np.all(processed[0, :, :] == 0)  # Top row should be black
    
    def test_preprocess_frame_aspect_ratio_preservation_crop(self):
        """Verify aspect ratio handling with crop mode."""
        config = CameraConfig(preprocessing_mode='crop')
        source = FrameSource(config)
        
        # Create wide frame (16:9 aspect ratio)
        frame = np.ones((480, 854, 3), dtype=np.uint8) * 128
        
        # Target is 4:3 aspect ratio
        target_size = (640, 480)
        processed = source._preprocess_frame(frame, target_size)
        
        # Verify output size matches target exactly
        assert processed.shape == (480, 640, 3)
    
    def test_preprocess_frame_no_resize(self):
        """Verify frame size is preserved when no target size specified."""
        config = CameraConfig()
        source = FrameSource(config)
        
        # Create test frame in BGR
        bgr_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr_frame[:, :, 0] = 255  # Blue channel
        
        # Preprocess without target size
        rgb_frame = source._preprocess_frame(bgr_frame, target_size=None)
        
        # Verify size is preserved
        assert rgb_frame.shape == (480, 640, 3)
        # Verify color conversion
        assert rgb_frame[0, 0, 2] == 255  # Red channel in RGB
        assert rgb_frame[0, 0, 0] == 0    # Blue channel in RGB


class TestFrameIteration:
    """Test frame iteration and end-of-stream handling."""
    
    @patch('cv.src.pipeline.capture.Path')
    @patch('cv2.VideoCapture')
    def test_frames_invalid_source_raises_error(self, mock_capture_class, mock_path_class):
        """Verify error is raised when video source cannot be opened."""
        # Mock Path to make file appear to exist
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.mp4'
        mock_path_class.return_value = mock_path
        
        # Mock VideoCapture to fail opening
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_capture_class.return_value = mock_cap
        
        config = CameraConfig(source="invalid.mp4")
        source = FrameSource(config)
        
        with pytest.raises(RuntimeError, match="Failed to open source"):
            # Trigger the generator
            next(source.frames())
    
    @patch('cv.src.pipeline.capture.Path')
    @patch('cv2.VideoCapture')
    def test_frames_end_of_stream_stops_iteration(self, mock_capture_class, mock_path_class):
        """Verify iteration stops gracefully at end of stream."""
        # Mock Path to make file appear to exist
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.mp4'
        mock_path_class.return_value = mock_path
        
        # Mock VideoCapture to return 3 frames then stop
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None)  # End of stream
        ]
        mock_cap.get.return_value = 30  # Mock FPS and other metadata
        mock_capture_class.return_value = mock_cap
        
        config = CameraConfig(source="test.mp4", width=640, height=480, fps=30)
        source = FrameSource(config)
        
        # Collect all frames
        frames = list(source.frames())
        
        # Verify we got exactly 3 frames
        assert len(frames) == 3
        
        # Verify release was called
        mock_cap.release.assert_called_once()
    
    @patch('cv.src.pipeline.capture.Path')
    @patch('cv2.VideoCapture')
    def test_frames_yields_preprocessed_frames(self, mock_capture_class, mock_path_class):
        """Verify frames are preprocessed before yielding."""
        # Mock Path to make file appear to exist
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.mp4'
        mock_path_class.return_value = mock_path
        
        # Mock VideoCapture
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        
        # Create BGR test frame
        bgr_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr_frame[:, :, 0] = 255  # Blue channel
        
        mock_cap.read.side_effect = [
            (True, bgr_frame.copy()),
            (False, None)  # End of stream
        ]
        mock_cap.get.return_value = 30
        mock_capture_class.return_value = mock_cap
        
        config = CameraConfig(source="test.mp4", width=320, height=240, fps=30)
        source = FrameSource(config)
        
        # Get first frame
        frame = next(source.frames())
        
        # Verify frame is resized and color converted
        assert frame.shape == (240, 320, 3)  # Resized
        assert frame[0, 0, 2] == 255  # Red channel (was blue in BGR)
        assert frame[0, 0, 0] == 0    # Blue channel (was red in BGR)


class TestVideoMetadataLogging:
    """Test video metadata extraction and logging."""
    
    @patch('cv2.VideoCapture')
    def test_log_video_metadata(self, mock_capture_class):
        """Verify video metadata is extracted and logged."""
        mock_cap = Mock()
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 1920,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_COUNT: 900
        }.get(prop, 0)
        
        config = CameraConfig()
        source = FrameSource(config)
        
        # Call metadata logging
        source._log_video_metadata(mock_cap)
        
        # Verify get was called for all metadata properties
        assert mock_cap.get.call_count >= 4


class TestIntegrationWithRealVideo:
    """Integration tests with actual video file (if available)."""
    
    def test_frames_with_sample_video(self):
        """Test frame iteration with sample video file if it exists."""
        sample_video = Path("data/samples/2025-03-29 20-06-31.mp4")
        
        if not sample_video.exists():
            pytest.skip("Sample video not available")
        
        config = CameraConfig(source=str(sample_video), width=640, height=480, fps=30)
        source = FrameSource(config)
        
        # Get first few frames
        frame_count = 0
        for frame in source.frames():
            assert frame.shape == (480, 640, 3)  # Verify shape
            assert frame.dtype == np.uint8  # Verify data type
            
            frame_count += 1
            if frame_count >= 5:  # Only test first 5 frames
                break
        
        assert frame_count == 5
