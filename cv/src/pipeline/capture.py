import logging
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameSource:
    """Video frame source with file ingestion and preprocessing.
    
    This class handles video file loading, validation, metadata extraction,
    and frame-by-frame iteration with preprocessing.
    
    Attributes:
        config: CameraConfig object containing source path and target settings
    """
    
    def __init__(self, config) -> None:
        """Initialize FrameSource with configuration.
        
        Args:
            config: CameraConfig object with source, width, height, fps settings
        """
        self.config = config
        logger.info(f"FrameSource initialized with source: {config.source}")

    def frames(self) -> Iterator[np.ndarray]:
        """Generate frames from video source with preprocessing.
        
        Yields:
            np.ndarray: Preprocessed frame in RGB color space
            
        Raises:
            RuntimeError: If video file cannot be opened or format is unsupported
        """
        source = self._parse_source(self.config.source)
        
        # Validate video file if it's a file path
        if isinstance(source, str):
            self._validate_video_file(source)
        
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            error_msg = f"Failed to open source: {self.config.source}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        # Configure live camera hardware for 1080p60 low-latency capture when source is a camera index
        if isinstance(source, int):
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                if self.config.width:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.width))
                if self.config.height:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.height))
                if self.config.fps:
                    cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))
            except Exception as e:
                logger.debug(f"Could not set live camera capture properties: {e}")

        # Extract and log video metadata
        self._log_video_metadata(cap)

        # Configure target size for resizing
        target_size = None
        if self.config.width and self.config.height:
            target_size = (self.config.width, self.config.height)

        frame_interval = 1.0 / self.config.fps if self.config.fps else None
        last_time = time.perf_counter()

        try:
            frame_count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    # End of stream reached
                    logger.info(f"End of stream reached after {frame_count} frames")
                    break

                # Preprocess frame
                frame = self._preprocess_frame(frame, target_size)
                
                # Debug logging for first frame
                if frame_count == 0 and hasattr(self.config, 'runtime') and self.config.runtime.debug:
                    logger.debug(
                        f"Frame {frame_count}: dimensions={frame.shape[1]}x{frame.shape[0]}, "
                        f"color_space=RGB, preprocessing_mode={getattr(self.config, 'preprocessing_mode', 'letterbox')}"
                    )
                
                frame_count += 1

                yield frame

                # Rate limiting for live sources
                if frame_interval:
                    elapsed = time.perf_counter() - last_time
                    sleep_time = frame_interval - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    last_time = time.perf_counter()
        finally:
            cap.release()
            logger.info("Video capture released")

    def _parse_source(self, source):
        """Parse source string to appropriate type.
        
        Args:
            source: Source identifier (camera index or file path)
            
        Returns:
            int or str: Parsed source (int for camera index, str for file path)
        """
        if isinstance(source, int):
            return source
        if isinstance(source, str) and source.isdigit():
            return int(source)
        return source

    def _validate_video_file(self, file_path: str) -> None:
        """Validate video file existence and format.
        
        Args:
            file_path: Path to video file
            
        Raises:
            RuntimeError: If file does not exist or format is unsupported
        """
        path = Path(file_path)
        
        # Check file existence
        if not path.exists():
            error_msg = f"Video file does not exist: {file_path}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        # Check file format (common video extensions)
        supported_formats = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v'}
        if path.suffix.lower() not in supported_formats:
            error_msg = f"Unsupported video format: {path.suffix}. Supported formats: {', '.join(supported_formats)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        logger.info(f"Video file validated: {file_path}")

    def _log_video_metadata(self, cap: cv2.VideoCapture) -> None:
        """Extract and log video metadata.
        
        Args:
            cap: OpenCV VideoCapture object
        """
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video metadata - Resolution: {width}x{height}, FPS: {fps:.2f}, Frame count: {frame_count}")

    def _preprocess_frame(self, frame: np.ndarray, target_size: tuple = None) -> np.ndarray:
        """Preprocess frame with aspect ratio preservation and color space conversion.
        
        Implements two preprocessing modes:
        - letterbox: Fit image inside target size, add black bars (preserves all content)
        - crop: Fill target size completely, crop excess (may lose edge content)
        
        Args:
            frame: Input frame in BGR color space
            target_size: Optional target size (width, height) for resizing
            
        Returns:
            np.ndarray: Preprocessed frame in RGB color space
        """
        # Convert from BGR to RGB color space first
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # If no target size, return RGB frame as-is
        if not target_size:
            return frame_rgb
        
        original_height, original_width = frame_rgb.shape[:2]
        target_width, target_height = target_size

        # Fast path: when input frame already matches target dimensions (e.g. native 1080p),
        # skip resize and canvas allocation completely
        if original_width == target_width and original_height == target_height:
            return frame_rgb
        
        # Calculate aspect ratios
        original_aspect = original_width / original_height
        target_aspect = target_width / target_height
        
        # Get preprocessing mode (default to letterbox)
        preprocessing_mode = getattr(self.config, 'preprocessing_mode', 'letterbox')
        
        if preprocessing_mode == 'letterbox':
            # Letterbox: fit image inside target size, add black bars
            if original_aspect > target_aspect:
                # Image is wider than target, fit to width
                new_width = target_width
                new_height = int(target_width / original_aspect)
            else:
                # Image is taller than target, fit to height
                new_height = target_height
                new_width = int(target_height * original_aspect)
            
            # Resize frame
            resized = cv2.resize(frame_rgb, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            if new_width == target_width and new_height == target_height:
                return resized
            
            # Create black canvas and place resized frame in center
            canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            y_offset = (target_height - new_height) // 2
            x_offset = (target_width - new_width) // 2
            canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
            
            return canvas
            
        elif preprocessing_mode == 'crop':
            # Crop: fill target size, crop excess
            if original_aspect > target_aspect:
                # Image is wider than target, crop width
                new_height = original_height
                new_width = int(original_height * target_aspect)
                x_offset = (original_width - new_width) // 2
                cropped = frame_rgb[:, x_offset:x_offset + new_width]
            else:
                # Image is taller than target, crop height
                new_width = original_width
                new_height = int(original_width / target_aspect)
                y_offset = (original_height - new_height) // 2
                cropped = frame_rgb[y_offset:y_offset + new_height, :]
            
            # Resize to target size
            return cv2.resize(cropped, target_size, interpolation=cv2.INTER_LINEAR)
            
        else:
            # Unknown mode, fall back to simple resize
            logger.warning(f"Unknown preprocessing_mode '{preprocessing_mode}', using simple resize")
            return cv2.resize(frame_rgb, target_size, interpolation=cv2.INTER_LINEAR)
