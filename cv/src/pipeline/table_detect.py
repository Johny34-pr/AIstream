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
    
    # HSV range for green / blue-green (teal) table felt
    GREEN_LOWER = np.array([30, 40, 40])
    GREEN_UPPER = np.array([102, 255, 255])
    
    # Stricter HSV range for bright tournament felt when room floor/carpet is also green
    BRIGHT_FELT_LOWER = np.array([35, 115, 145])
    BRIGHT_FELT_UPPER = np.array([102, 255, 255])
    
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
        self._cached_polygon: Optional[np.ndarray] = None
        self._frame_count = 0
        self._detection_confidence = 0.0
        self._locked = False
        self._yolo_table_bbox: Optional[Tuple[int, int, int, int]] = None
        
        # Try to load YOLO model for table detection
        weights_candidate = None
        if config and getattr(config, "weights_path", ""):
            weights_candidate = Path(config.weights_path)
            if not weights_candidate.exists():
                alt = Path(__file__).parent.parent.parent / config.weights_path
                if alt.exists():
                    weights_candidate = alt

        if weights_candidate is not None and weights_candidate.exists():
            try:
                from ultralytics import YOLO
                self._yolo_model = YOLO(str(weights_candidate))
                logger.info(f"YOLO model loaded for table detection: {weights_candidate}")
            except Exception as e:
                logger.warning(f"Could not load YOLO for table detection: {e}. "
                               "Falling back to color-only detection.")
        else:
            logger.info("Table detection using color segmentation (no YOLO)")
    
    def detect_table(self, frame: np.ndarray) -> Dict[str, int]:
        """Detect the table boundaries in the frame once and keep them constant.
        
        Since the camera and billiard table are stationary, once the table area
        is successfully detected it is locked as a constant for the entire run.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            Dictionary with x_min, x_max, y_min, y_max of the playable area
        """
        self._frame_count += 1
        
        # Once the table is detected and locked, return the constant bounds immediately
        if self._locked and self._cached_bounds is not None:
            return self._cached_bounds
        
        # Optional Phase 1: Use YOLOv8 neural network on the first frame to locate table region (COCO class 60)
        if self._yolo_model is not None and self._frame_count == 1:
            try:
                results = self._yolo_model.predict(frame, classes=[60], conf=0.20, verbose=False)
                if results and len(results[0].boxes) > 0:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    # Pick largest detected table box
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    best_idx = int(np.argmax(areas))
                    bx1, by1, bx2, by2 = [int(v) for v in boxes[best_idx]]
                    self._yolo_table_bbox = (bx1, by1, bx2, by2)
                    logger.info(f"YOLOv8 detected billiard table region: ({bx1}, {by1}) -> ({bx2}, {by2})")
            except Exception as e:
                logger.debug(f"YOLOv8 table region inference skipped: {e}")

        # Phase 2: Detect playable green/teal felt surface
        bounds = self._detect_green_surface(frame)
        
        if bounds is not None:
            self._cached_bounds = bounds
            self._locked = True
            logger.info(f"Table detected and locked (constant): x=[{bounds['x_min']}, {bounds['x_max']}], "
                       f"y=[{bounds['y_min']}, {bounds['y_max']}] "
                       f"(confidence={self._detection_confidence:.2f})")
        elif self._cached_bounds is None:
            # Fallback to full frame until a valid table surface is detected
            h, w = frame.shape[:2]
            self._cached_bounds = {"x_min": 0, "x_max": w, "y_min": 0, "y_max": h}
            self._cached_mask = np.full((h, w), 255, dtype=np.uint8)
            self._cached_polygon = None
            self._detection_confidence = 0.3
            logger.warning("Could not detect table yet, using full frame as temporary fallback")
        
        return self._cached_bounds
    
    def get_table_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get a binary mask of the table surface area.
        
        Once the table is detected and locked, returns the constant mask.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            Binary mask (uint8) where 255 = table surface, 0 = not table
        """
        if self._locked and self._cached_mask is not None:
            return self._cached_mask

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
        x, y, w, h = cv2.boundingRect(largest_contour)
        rect_ratio = (w * h) / frame_area if frame_area > 0 else 0.0
        rectangularity = area / (w * h) if (w * h) > 0 else 0.0
        
        # If green mask bounding box covers >55% of the frame or has low rectangularity
        # (e.g., room floor/carpet is also green and merges with the table), refine with
        # stricter saturation/value felt mask to isolate the illuminated foreground table.
        if area_ratio > 0.55 or rect_ratio > 0.55 or rectangularity < 0.55:
            bright_mask = cv2.inRange(hsv, self.BRIGHT_FELT_LOWER, self.BRIGHT_FELT_UPPER)
            bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
            bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)
            bright_contours, _ = cv2.findContours(
                bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if bright_contours:
                best_bright = max(bright_contours, key=cv2.contourArea)
                bright_area = cv2.contourArea(best_bright)
                if bright_area / frame_area >= 0.10:
                    largest_contour = best_bright
                    area = bright_area
                    area_ratio = area / frame_area
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    mask = bright_mask
        
        if area_ratio < 0.1:  # Table should be at least 10% of frame
            self._detection_confidence = 0.0
            return None
        
        # Add small margin
        margin = 10
        x_min = max(0, x - margin)
        y_min = max(0, y - margin)
        x_max = min(frame.shape[1], x + w + margin)
        y_max = min(frame.shape[0], y + h + margin)
        
        # Build convex hull polygon mask of the playable table surface
        # (fills interior holes caused by balls/pins while excluding non-table corners)
        hull = cv2.convexHull(largest_contour)
        hull_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 255)
        if margin > 0:
            dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
            hull_mask = cv2.dilate(hull_mask, dilate_kernel)

        # Confidence based on area ratio and solidity/rectangularity
        rect_area = w * h
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 0 else 0.0
        rectangularity = area / rect_area if rect_area > 0 else 0.0
        shape_score = max(rectangularity, solidity * 0.9)
        self._detection_confidence = min(area_ratio * 3.8, 1.0) * shape_score
        
        self._cached_mask = hull_mask
        self._cached_polygon = hull
        
        return {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max
        }
    
    def is_inside_table(self, x: float, y: float) -> bool:
        """Check whether a point (x, y) lies inside the detected table area."""
        if self._cached_bounds is None:
            return True
        b = self._cached_bounds
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            return False
        if self._cached_mask is not None:
            iy, ix = int(round(y)), int(round(x))
            h, w = self._cached_mask.shape[:2]
            if 0 <= iy < h and 0 <= ix < w:
                return bool(self._cached_mask[iy, ix] > 0)
        return True

    @property
    def bounds(self) -> Optional[Dict[str, int]]:
        """Currently cached table bounds."""
        return self._cached_bounds

    @property
    def mask(self) -> Optional[np.ndarray]:
        """Binary mask (uint8) of the detected playable table area."""
        return self._cached_mask

    @property
    def polygon(self) -> Optional[np.ndarray]:
        """Convex hull polygon of the detected playable table area."""
        return self._cached_polygon
    
    @property
    def confidence(self) -> float:
        """Detection confidence of the current bounds."""
        return self._detection_confidence

    @property
    def is_locked(self) -> bool:
        """True once the table area has been detected and locked as a constant."""
        return self._locked
