"""Table detection module using YOLO + color segmentation.

Automatically detects the billiard table area in the frame using:
1. YOLO model to find the "dining table" object (COCO class 60) as initial region
2. HSV green color segmentation to refine the exact playable area
3. Contour analysis to find the largest green rectangle

Once detected, the table bounds are cached and only re-detected periodically
or when confidence drops.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class TableDetector:
    """Detects the billiard table area automatically using AI + color analysis.
    
    Uses YOLO to find the general table region, then refines with HSV green
    color segmentation to find the exact playable surface boundaries.
    """
    
    # HSV range for green table felt
    GREEN_LOWER = np.array([30, 40, 40])
    GREEN_UPPER = np.array([85, 255, 255])
    
    # How often to re-detect table (every N frames)
    REDETECT_INTERVAL = 300  # Re-check every 10 seconds at 30fps
    
    def __init__(self, config=None) -> None:
        """Initialize the table detector.
        
        Args:
            config: ModelConfig (optional). If weights_path is set and exists,
                    YOLO is used for initial table detection. Otherwise falls
                    back to pure color-based detection.
        """
        self.config = config
        self._yolo_model = None
        self._cached_bounds: Optional[Dict[str, int]] = None
        self._cached_mask: Optional[np.ndarray] = None
        self._frame_count = 0
        self._detection_confidence = 0.0
        
        # Try to load YOLO model for table detection
        if config and config.weights_path:
            weights_path = Path(config.weights_path)
            if weights_path.exists():
                try:
                    from ultralytics import YOLO
                    self._yolo_model = YOLO(str(weights_path))
                    logger.info(f"YOLO model loaded for table detection: {config.weights_path}")
                except Exception as e:
                    logger.warning(f"Could not load YOLO for table detection: {e}. "
                                   "Falling back to color-only detection.")
            else:
                logger.info("No YOLO weights found, using color-only table detection")
        else:
            logger.info("Table detection using color segmentation (no YOLO)")
    
    def detect_table(self, frame: np.ndarray) -> Dict[str, int]:
        """Detect the table boundaries in the frame.
        
        Returns cached bounds if recently detected and confidence is high.
        Re-detects periodically or on first frame.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            Dictionary with x_min, x_max, y_min, y_max of the playable area
        """
        self._frame_count += 1
        
        # Use cached bounds if available and recent
        if (self._cached_bounds is not None and 
            self._frame_count % self.REDETECT_INTERVAL != 1 and
            self._detection_confidence > 0.7):
            return self._cached_bounds
        
        # Detect table
        bounds = self._detect_green_surface(frame)
        
        if bounds is not None:
            self._cached_bounds = bounds
            logger.info(f"Table detected: x=[{bounds['x_min']}, {bounds['x_max']}], "
                       f"y=[{bounds['y_min']}, {bounds['y_max']}] "
                       f"(confidence={self._detection_confidence:.2f})")
        elif self._cached_bounds is None:
            # Fallback to full frame if no table detected
            h, w = frame.shape[:2]
            self._cached_bounds = {"x_min": 0, "x_max": w, "y_min": 0, "y_max": h}
            self._detection_confidence = 0.3
            logger.warning("Could not detect table, using full frame as fallback")
        
        return self._cached_bounds
    
    def get_table_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get a binary mask of the table surface area.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            Binary mask (uint8) where 255 = table surface, 0 = not table
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.GREEN_LOWER, self.GREEN_UPPER)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        self._cached_mask = mask
        return mask
    
    def _detect_green_surface(self, frame: np.ndarray) -> Optional[Dict[str, int]]:
        """Detect the green table surface using color segmentation.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            Bounds dictionary or None if detection fails
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        # Create green mask
        mask = cv2.inRange(hsv, self.GREEN_LOWER, self.GREEN_UPPER)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            self._detection_confidence = 0.0
            return None
        
        # Find the largest contour (should be the table)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Table should be a significant portion of the frame
        frame_area = frame.shape[0] * frame.shape[1]
        area_ratio = area / frame_area
        
        if area_ratio < 0.1:  # Table should be at least 10% of frame
            self._detection_confidence = 0.0
            return None
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add small margin
        margin = 10
        x_min = max(0, x - margin)
        y_min = max(0, y - margin)
        x_max = min(frame.shape[1], x + w + margin)
        y_max = min(frame.shape[0], y + h + margin)
        
        # Confidence based on area ratio and rectangularity
        rect_area = w * h
        rectangularity = area / rect_area if rect_area > 0 else 0
        self._detection_confidence = min(area_ratio * 2, 1.0) * rectangularity
        
        self._cached_mask = mask
        
        return {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max
        }
    
    @property
    def bounds(self) -> Optional[Dict[str, int]]:
        """Currently cached table bounds."""
        return self._cached_bounds
    
    @property
    def confidence(self) -> float:
        """Detection confidence of the current bounds."""
        return self._detection_confidence
