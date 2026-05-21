"""Ball detector module using color-based detection.

Detects billiard balls on a green table by their color (red, yellow, white)
using HSV color space filtering and contour detection. This approach is more
reliable than a generic YOLO model for this specific use case.
"""

import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# Ball color class IDs
BALL_WHITE = 0   # White (cue ball)
BALL_YELLOW = 1  # Yellow ball
BALL_RED = 2     # Red ball


@dataclass
class Detection:
    """Represents a single ball detection in a frame.
    
    Attributes:
        bbox: Bounding box coordinates (x, y, width, height)
        confidence: Detection confidence score [0, 1]
        class_id: Ball class identifier (0=white/cue, 1=yellow, 2=red)
        frame_id: Frame number where detection occurred
        color_name: Human-readable color name
    """
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float
    class_id: int
    frame_id: int
    color_name: str = ""


class Detector:
    """Ball detector using HSV color-based detection.
    
    Detects red, yellow, and white billiard balls on a green table surface
    using color filtering in HSV space, morphological operations, and
    contour detection with circularity filtering.
    """
    
    # HSV color ranges for ball detection (tuned for green table background)
    # Format: (lower_bound, upper_bound) in HSV space
    # H: 0-179, S: 0-255, V: 0-255
    
    # Red has two ranges in HSV (wraps around 0/180)
    RED_LOWER_1 = np.array([0, 100, 100])
    RED_UPPER_1 = np.array([10, 255, 255])
    RED_LOWER_2 = np.array([160, 100, 100])
    RED_UPPER_2 = np.array([179, 255, 255])
    
    # Yellow range
    YELLOW_LOWER = np.array([15, 80, 120])
    YELLOW_UPPER = np.array([40, 255, 255])
    
    # White range (high value, low saturation)
    WHITE_LOWER = np.array([0, 0, 180])
    WHITE_UPPER = np.array([179, 60, 255])
    
    # Ball size constraints (in pixels, diameter)
    MIN_BALL_DIAMETER = 15
    MAX_BALL_DIAMETER = 80
    
    # Circularity threshold (1.0 = perfect circle)
    MIN_CIRCULARITY = 0.5

    def __init__(self, config=None) -> None:
        """Initialize the color-based detector.
        
        Args:
            config: ModelConfig object (used for compatibility, most settings
                    are handled internally for color detection)
        """
        self.config = config
        self.frame_counter = 0
        
        # Allow config to override ball size if provided
        if config and hasattr(config, 'min_ball_diameter'):
            self.MIN_BALL_DIAMETER = config.min_ball_diameter
        if config and hasattr(config, 'max_ball_diameter'):
            self.MAX_BALL_DIAMETER = config.max_ball_diameter
        
        logger.info("Color-based ball detector initialized")
        logger.info(f"Detecting: RED, YELLOW, WHITE balls on green table")
        logger.info(f"Ball diameter range: {self.MIN_BALL_DIAMETER}-{self.MAX_BALL_DIAMETER}px")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect billiard balls in a frame using color filtering.
        
        Args:
            frame: Input frame as numpy array (RGB format)
            
        Returns:
            List of Detection objects for balls detected in the frame
        """
        self.frame_counter += 1
        
        # Convert RGB to HSV for color-based detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        detections = []
        
        # Detect each ball color
        red_detections = self._detect_color(
            hsv, frame, BALL_RED, "red", 
            [(self.RED_LOWER_1, self.RED_UPPER_1), (self.RED_LOWER_2, self.RED_UPPER_2)]
        )
        detections.extend(red_detections)
        
        yellow_detections = self._detect_color(
            hsv, frame, BALL_YELLOW, "yellow",
            [(self.YELLOW_LOWER, self.YELLOW_UPPER)]
        )
        detections.extend(yellow_detections)
        
        white_detections = self._detect_color(
            hsv, frame, BALL_WHITE, "white",
            [(self.WHITE_LOWER, self.WHITE_UPPER)]
        )
        detections.extend(white_detections)
        
        if detections:
            logger.debug(f"Frame {self.frame_counter}: Detected {len(detections)} balls "
                        f"(R:{len(red_detections)}, Y:{len(yellow_detections)}, W:{len(white_detections)})")
        else:
            logger.debug(f"Frame {self.frame_counter}: No balls detected")
        
        return detections
    
    def _detect_color(self, hsv: np.ndarray, frame: np.ndarray, 
                      class_id: int, color_name: str,
                      hsv_ranges: List[Tuple[np.ndarray, np.ndarray]]) -> List[Detection]:
        """Detect balls of a specific color.
        
        Args:
            hsv: Frame in HSV color space
            frame: Original frame in RGB (for confidence estimation)
            class_id: Ball class ID to assign
            color_name: Human-readable color name
            hsv_ranges: List of (lower, upper) HSV range tuples
            
        Returns:
            List of Detection objects for this color
        """
        # Create combined mask from all HSV ranges
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in hsv_ranges:
            range_mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.bitwise_or(mask, range_mask)
        
        # Morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill small holes
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            # Filter by area (ball size)
            area = cv2.contourArea(contour)
            min_area = (self.MIN_BALL_DIAMETER / 2) ** 2 * 3.14
            max_area = (self.MAX_BALL_DIAMETER / 2) ** 2 * 3.14
            
            if area < min_area or area > max_area:
                continue
            
            # Filter by circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * 3.14159 * area / (perimeter * perimeter)
            
            if circularity < self.MIN_CIRCULARITY:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by aspect ratio (balls should be roughly square)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                continue
            
            # Compute confidence based on circularity and color saturation
            confidence = min(circularity, 1.0) * 0.8 + 0.2
            
            detection = Detection(
                bbox=(x, y, w, h),
                confidence=confidence,
                class_id=class_id,
                frame_id=self.frame_counter,
                color_name=color_name
            )
            detections.append(detection)
        
        return detections
