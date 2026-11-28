"""Ball detector module using color-based detection.

Detects billiard balls on a green table by their color (red, yellow, white)
using HSV color space filtering and contour detection. This approach is more
reliable than a generic YOLO model for this specific use case.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .ai_classifier import BilliardAIClassifier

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
    
    # Yellow range (high saturation to avoid warm-lit white balls)
    YELLOW_LOWER = np.array([14, 110, 120])
    YELLOW_UPPER = np.array([35, 255, 255])
    
    # White range (high value, low-to-moderate saturation under warm table lighting)
    WHITE_LOWER = np.array([0, 0, 180])
    WHITE_UPPER = np.array([179, 60, 255])
    WARM_WHITE_LOWER = np.array([14, 60, 195])
    WARM_WHITE_UPPER = np.array([38, 108, 255])
    
    # Ball size constraints (in pixels, diameter)
    MIN_BALL_DIAMETER = 15
    MAX_BALL_DIAMETER = 80
    
    # Circularity threshold (1.0 = perfect circle)
    MIN_CIRCULARITY = 0.5

    def __init__(
        self,
        config=None,
        table_bounds: Optional[Dict[str, float]] = None,
        table_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the color-based detector.
        
        Args:
            config: ModelConfig object (used for compatibility, most settings
                    are handled internally for color detection)
            table_bounds: Optional table boundary dict (x_min, x_max, y_min, y_max)
                          restricting all detection computations to the table ROI.
            table_mask: Optional binary mask (uint8) of the playable table surface.
        """
        self.config = config
        self.frame_counter = 0
        self.table_bounds: Optional[Dict[str, float]] = table_bounds
        self.table_mask: Optional[np.ndarray] = table_mask
        self.excluded_boxes: List[Tuple[int, int, int, int]] = []
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._cached_mask_key: Optional[Tuple] = None
        self._cached_roi_mask: Optional[np.ndarray] = None
        self._cached_small_mask: Optional[np.ndarray] = None

        # Initialize AI neural network patch classifier (BilliardCNN)
        device = getattr(config, "device", "cpu") if config else "cpu"
        self.ai_classifier = BilliardAIClassifier(device=device)

        # Initialize YOLOv8 neural network when weights_path is configured
        self.detection_mode = getattr(config, "detection_mode", "hybrid") if config else "hybrid"
        self.yolo_interval = 30
        self._yolo_model = None
        if config and getattr(config, "weights_path", "") and self.detection_mode in ("yolo", "hybrid"):
            wp = Path(config.weights_path)
            if not wp.exists():
                alt = Path(__file__).parent.parent.parent / config.weights_path
                if alt.exists():
                    wp = alt
            if wp.exists():
                try:
                    from ultralytics import YOLO
                    self._yolo_model = YOLO(str(wp))
                    logger.info(f"YOLOv8 object detector loaded: {wp} (mode={self.detection_mode})")
                except Exception as e:
                    logger.warning(f"Failed to load YOLOv8 model from {wp}: {e}")
        
        # Allow config to override ball size if provided
        if config and hasattr(config, 'min_ball_diameter'):
            self.MIN_BALL_DIAMETER = config.min_ball_diameter
        if config and hasattr(config, 'max_ball_diameter'):
            self.MAX_BALL_DIAMETER = config.max_ball_diameter
        
        logger.info("Color-based ball detector initialized")
        logger.info("Detecting: RED, YELLOW, WHITE balls strictly within table area")
        logger.info(f"Ball diameter range: {self.MIN_BALL_DIAMETER}-{self.MAX_BALL_DIAMETER}px")

    def detect(
        self,
        frame: np.ndarray,
        table_bounds: Optional[Dict[str, float]] = None,
        table_mask: Optional[np.ndarray] = None,
    ) -> List[Detection]:
        """Detect billiard balls in a frame using color filtering strictly within the table ROI.
        
        Args:
            frame: Input frame as numpy array (RGB format)
            table_bounds: Optional override for table boundary dict (x_min, x_max, y_min, y_max)
            table_mask: Optional override for binary mask of the playable table surface
            
        Returns:
            List of Detection objects for balls detected inside the table area
        """
        self.frame_counter += 1

        if frame is None or frame.size == 0:
            return []

        h_frame, w_frame = frame.shape[:2]
        bounds = table_bounds if table_bounds is not None else self.table_bounds
        mask_full = table_mask if table_mask is not None else self.table_mask

        # Crop frame to detected billiard table bounds so all HSV & contour computations
        # run exclusively inside the table region
        if bounds is not None:
            x1 = max(0, min(w_frame, int(bounds.get("x_min", 0))))
            x2 = max(0, min(w_frame, int(bounds.get("x_max", w_frame))))
            y1 = max(0, min(h_frame, int(bounds.get("y_min", 0))))
            y2 = max(0, min(h_frame, int(bounds.get("y_max", h_frame))))
            if x2 <= x1 or y2 <= y1:
                return []
            roi_frame = frame[y1:y2, x1:x2]
        else:
            x1, y1, x2, y2 = 0, 0, w_frame, h_frame
            roi_frame = frame

        # Build or reuse cached ROI mask if a playable-surface polygon mask or pin exclusion boxes exist
        roi_h, roi_w = roi_frame.shape[:2]
        roi_mask: Optional[np.ndarray] = None
        small_mask: Optional[np.ndarray] = None
        has_valid_mask = mask_full is not None and mask_full.shape[:2] == (h_frame, w_frame)
        if has_valid_mask or self.excluded_boxes:
            mask_key = (
                id(mask_full) if has_valid_mask else 0,
                (x1, y1, x2, y2),
                (roi_h, roi_w),
                tuple(self.excluded_boxes),
            )
            if mask_key == self._cached_mask_key and self._cached_roi_mask is not None:
                roi_mask = self._cached_roi_mask
                small_mask = self._cached_small_mask
            else:
                if has_valid_mask:
                    roi_mask = mask_full[y1:y2, x1:x2].copy()
                else:
                    roi_mask = np.full((roi_h, roi_w), 255, dtype=np.uint8)
                if self.excluded_boxes:
                    for bx, by, bw, bh in self.excluded_boxes:
                        ex1 = max(0, bx - x1 - 2)
                        ey1 = max(0, by - y1 - 2)
                        ex2 = min(roi_w, bx + bw - x1 + 2)
                        ey2 = min(roi_h, by + bh - y1 + 2)
                        if ex2 > ex1 and ey2 > ey1:
                            roi_mask[ey1:ey2, ex1:ex2] = 0
                if roi_h >= 200 and roi_w >= 400:
                    small_mask = cv2.resize(
                        roi_mask, (roi_w // 2, roi_h // 2), interpolation=cv2.INTER_NEAREST
                    )
                self._cached_mask_key = mask_key
                self._cached_roi_mask = roi_mask
                self._cached_small_mask = small_mask

        color_specs = (
            (
                BALL_RED,
                "red",
                [(self.RED_LOWER_1, self.RED_UPPER_1), (self.RED_LOWER_2, self.RED_UPPER_2)],
            ),
            (
                BALL_YELLOW,
                "yellow",
                [(self.YELLOW_LOWER, self.YELLOW_UPPER)],
            ),
            (
                BALL_WHITE,
                "white",
                [(self.WHITE_LOWER, self.WHITE_UPPER), (self.WARM_WHITE_LOWER, self.WARM_WHITE_UPPER)],
            ),
        )

        detections: List[Detection] = []

        # Fast two-stage coarse-to-fine detection for high-resolution (e.g. 1080p) table ROIs:
        # 1. Identify candidate ball bounding boxes at 1/2 resolution (4x fewer pixels)
        # 2. Run exact full-resolution HSV + morphology + contour circularity on candidate patches
        if roi_h >= 200 and roi_w >= 400:
            sw, sh = roi_w // 2, roi_h // 2
            small_rgb = cv2.resize(roi_frame, (sw, sh), interpolation=cv2.INTER_NEAREST)
            small_hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)

            for class_id, color_name, ranges in color_specs:
                cm = cv2.inRange(small_hsv, ranges[0][0], ranges[0][1])
                for lower, upper in ranges[1:]:
                    cv2.bitwise_or(cm, cv2.inRange(small_hsv, lower, upper), dst=cm)
                if small_mask is not None:
                    cv2.bitwise_and(cm, small_mask, dst=cm)

                cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                boxes: List[List[int]] = []
                for c in cnts:
                    sx, sy, cw, ch = cv2.boundingRect(c)
                    if cw < 4 or ch < 4:
                        continue
                    px1 = max(0, sx * 2 - 8)
                    py1 = max(0, sy * 2 - 8)
                    px2 = min(roi_w, (sx + cw) * 2 + 8)
                    py2 = min(roi_h, (sy + ch) * 2 + 8)
                    boxes.append([px1, py1, px2, py2])

                # Merge overlapping full-res candidate boxes so balls are never split or duplicated
                merged = self._merge_boxes(boxes)
                for px1, py1, px2, py2 in merged:
                    patch_rgb = roi_frame[py1:py2, px1:px2]
                    patch_hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
                    patch_mask = roi_mask[py1:py2, px1:px2] if roi_mask is not None else None
                    detections.extend(
                        self._detect_color(
                            patch_hsv,
                            patch_rgb,
                            class_id,
                            color_name,
                            ranges,
                            offset=(x1 + px1, y1 + py1),
                            roi_mask=patch_mask,
                        )
                    )
        else:
            # Direct full-ROI pass for small frames / crops
            hsv = cv2.cvtColor(roi_frame, cv2.COLOR_RGB2HSV)
            for class_id, color_name, ranges in color_specs:
                detections.extend(
                    self._detect_color(
                        hsv,
                        roi_frame,
                        class_id,
                        color_name,
                        ranges,
                        offset=(x1, y1),
                        roi_mask=roi_mask,
                    )
                )

        # AI neural network classification & confidence refinement (BilliardCNN + YOLOv8)
        if detections and self.ai_classifier.is_ready:
            patches: List[np.ndarray] = []
            for d in detections:
                bx, by, bw, bh = d.bbox
                px1 = max(0, bx)
                py1 = max(0, by)
                px2 = min(w_frame, bx + bw)
                py2 = min(h_frame, by + bh)
                patch = frame[py1:py2, px1:px2]
                patches.append(patch if patch.size > 0 else np.zeros((16, 16, 3), dtype=np.uint8))

            ai_preds = self.ai_classifier.classify_patches(patches)
            target_prob_idx = {BALL_WHITE: 0, BALL_YELLOW: 1, BALL_RED: 2}
            for d, (_, _, probs) in zip(detections, ai_preds):
                p_idx = target_prob_idx.get(d.class_id, 0)
                ai_prob = float(probs[p_idx]) if p_idx < len(probs) else 0.5
                d.confidence = round(min(1.0, 0.65 * d.confidence + 0.35 * max(ai_prob, 0.3)), 4)

        if detections:
            logger.debug(f"Frame {self.frame_counter}: Detected {len(detections)} balls")
        else:
            logger.debug(f"Frame {self.frame_counter}: No balls detected")
        
        return detections

    @staticmethod
    def _merge_boxes(boxes: List[List[int]]) -> List[List[int]]:
        """Merge overlapping [x1, y1, x2, y2] candidate boxes."""
        if len(boxes) <= 1:
            return boxes
        merged = [b[:] for b in boxes]
        changed = True
        while changed:
            changed = False
            out: List[List[int]] = []
            used = [False] * len(merged)
            for i in range(len(merged)):
                if used[i]:
                    continue
                ax1, ay1, ax2, ay2 = merged[i]
                for j in range(i + 1, len(merged)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2 = merged[j]
                    if not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1):
                        ax1 = min(ax1, bx1)
                        ay1 = min(ay1, by1)
                        ax2 = max(ax2, bx2)
                        ay2 = max(ay2, by2)
                        used[j] = True
                        changed = True
                out.append([ax1, ay1, ax2, ay2])
            merged = out
        return merged
    
    def _detect_color(self, hsv: np.ndarray, frame: np.ndarray, 
                      class_id: int, color_name: str,
                      hsv_ranges: List[Tuple[np.ndarray, np.ndarray]],
                      offset: Tuple[int, int] = (0, 0),
                      roi_mask: Optional[np.ndarray] = None) -> List[Detection]:
        """Detect balls of a specific color inside the table ROI.
        
        Args:
            hsv: Table ROI in HSV color space
            frame: Table ROI in RGB
            class_id: Ball class ID to assign
            color_name: Human-readable color name
            hsv_ranges: List of (lower, upper) HSV range tuples
            offset: (x_offset, y_offset) of the table ROI in full-frame coordinates
            roi_mask: Optional binary mask of the playable table surface within the ROI
            
        Returns:
            List of Detection objects for this color
        """
        # Create combined mask from all HSV ranges without extra zero-buffer allocation
        mask = cv2.inRange(hsv, hsv_ranges[0][0], hsv_ranges[0][1])
        for lower, upper in hsv_ranges[1:]:
            cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper), dst=mask)

        # Restrict strictly to playable table surface mask if available
        if roi_mask is not None:
            cv2.bitwise_and(mask, roi_mask, dst=mask)
        
        # Morphological operations to clean up noise (in-place using pre-allocated kernel)
        cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel, dst=mask)   # Remove small noise
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel, dst=mask)  # Fill small holes
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        ox, oy = offset
        roi_h, roi_w = hsv.shape[:2]
        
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
            
            # Get bounding box in ROI coordinates
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by aspect ratio (balls should be roughly square)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                continue

            # Ensure ball center lies within the playable table mask
            cx_local = int(round(x + w / 2.0))
            cy_local = int(round(y + h / 2.0))
            if not (0 <= cx_local < roi_w and 0 <= cy_local < roi_h):
                continue
            if roi_mask is not None and roi_mask[cy_local, cx_local] == 0:
                continue
            
            # Compute confidence based on circularity and color saturation
            confidence = min(circularity, 1.0) * 0.8 + 0.2
            
            detection = Detection(
                bbox=(x + ox, y + oy, w, h),
                confidence=confidence,
                class_id=class_id,
                frame_id=self.frame_counter,
                color_name=color_name
            )
            detections.append(detection)
        
        return detections
