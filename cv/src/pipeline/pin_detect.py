"""Pin (bábu/fa) detector for Magyar Bábus Biliárd.

Automatically detects standing wooden pins on the billiard table using
computer vision. Pins are:
- Tall, narrow (vertical) objects on the green table
- Arranged in a single horizontal line near the table center
- 2 brown pins on each end, 1 red pin in the middle (5 total)
- Significantly different in color from the green table surface

Detection approach:
1. Find non-green vertical blobs on the table surface (standing pins)
2. Filter by shape: tall and narrow (aspect ratio > 1.5)
3. Filter by size: small objects (not balls, not players)
4. Group into a horizontal line (pins are in a row)
5. Track state changes: if a pin disappears from its position → knocked down
6. If it reappears → reset (player put it back)
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PinState(Enum):
    """State of a single pin."""
    STANDING = "standing"
    KNOCKED = "knocked"
    UNKNOWN = "unknown"


@dataclass
class DetectedPin:
    """A detected pin with its properties."""
    position: Tuple[int, int]  # Center position (x, y)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    color: str  # "brown" or "red"
    state: PinState = PinState.STANDING
    frames_missing: int = 0
    frames_present: int = 0
    last_seen_frame: int = 0


class PinDetector:
    """Automatically detects and tracks pins in Magyar Bábus Biliárd.
    
    Uses color segmentation to find non-green vertical objects on the table,
    then identifies them as pins based on shape, size, and arrangement.
    Tracks their state (standing/knocked) over time.
    """
    
    # HSV ranges for pin colors (on green table background)
    # Brown/wooden pins
    BROWN_LOWER = np.array([5, 30, 40])
    BROWN_UPPER = np.array([25, 200, 200])
    
    # Red pin (middle)
    RED_LOWER_1 = np.array([0, 80, 60])
    RED_UPPER_1 = np.array([12, 255, 255])
    RED_LOWER_2 = np.array([160, 80, 60])
    RED_UPPER_2 = np.array([179, 255, 255])
    
    # General "not green" mask for finding any pin
    GREEN_LOWER = np.array([30, 40, 40])
    GREEN_UPPER = np.array([85, 255, 255])
    
    # Pin shape constraints
    MIN_PIN_HEIGHT = 15       # Minimum height in pixels
    MAX_PIN_HEIGHT = 120      # Maximum height in pixels
    MIN_PIN_WIDTH = 4         # Minimum width in pixels
    MAX_PIN_WIDTH = 40        # Maximum width in pixels
    MIN_ASPECT_RATIO = 1.3    # Pins are taller than wide
    MAX_ASPECT_RATIO = 8.0    # But not infinitely thin
    
    # State change thresholds
    FRAMES_TO_CONFIRM_KNOCKED = 8   # Frames pin must be missing to confirm knockdown
    FRAMES_TO_CONFIRM_RESET = 10    # Frames pin must be present to confirm reset
    
    # How often to do full re-detection
    FULL_DETECT_INTERVAL = 60  # Every 2 seconds at 30fps
    
    def __init__(self, pins_config: List[Dict] = None, table_bounds: Dict[str, int] = None) -> None:
        """Initialize the pin detector.
        
        Args:
            pins_config: Optional pre-configured pin positions (ignored — auto-detected)
            table_bounds: Table boundary dict (used to focus search area)
        """
        self.table_bounds = table_bounds
        self.pins: Dict[str, DetectedPin] = {}
        self._frame_count = 0
        self._initialized = False
        self._initial_pin_count = 0
        self._detection_region = None  # Region of interest for pin detection
        
        logger.info("PinDetector initialized (auto-detection mode)")
        logger.info("Will detect pins automatically from video frames")
    
    def update(self, frame: np.ndarray, frame_id: int = 0) -> List[Dict]:
        """Update pin states based on current frame.
        
        On first frames: auto-detects pin positions.
        On subsequent frames: monitors for state changes (knockdown/reset).
        
        Args:
            frame: Current frame in RGB format
            frame_id: Current frame number
            
        Returns:
            List of state change event dicts
        """
        self._frame_count = frame_id
        events = []
        
        # Phase 1: Initial detection (first ~10 frames)
        if not self._initialized:
            if frame_id >= 5:  # Wait a few frames for stable image
                self._auto_detect_pins(frame)
                if self.pins:
                    self._initialized = True
                    self._initial_pin_count = len(self.pins)
                    logger.info(f"Auto-detected {len(self.pins)} pins")
            return events
        
        # Phase 2: Monitor pin states
        current_detections = self._find_pin_candidates(frame)
        events = self._update_pin_states(current_detections, frame_id)
        
        # Periodic full re-detection to handle drift
        if frame_id % self.FULL_DETECT_INTERVAL == 0:
            self._refresh_standing_pins(frame)
        
        return events
    
    def _auto_detect_pins(self, frame: np.ndarray) -> None:
        """Automatically detect pins in the frame.
        
        Finds vertical non-green objects arranged in a horizontal line
        near the center of the table.
        
        Args:
            frame: Current frame in RGB format
        """
        candidates = self._find_pin_candidates(frame)
        
        if len(candidates) < 3:
            logger.debug(f"Only {len(candidates)} pin candidates found, waiting...")
            return
        
        # Filter: pins should be roughly in a horizontal line
        # Sort by x position
        candidates.sort(key=lambda c: c["cx"])
        
        # Find the best horizontal line of candidates
        line_candidates = self._find_horizontal_line(candidates)
        
        if len(line_candidates) < 3:
            logger.debug(f"Could not find horizontal line of pins")
            return
        
        # Create pin entries
        self.pins.clear()
        for i, cand in enumerate(line_candidates):
            # Determine color based on position (outer = brown, middle = red)
            n = len(line_candidates)
            if n >= 5:
                # Standard 5-pin: 2 brown, 1 red, 2 brown
                if i == n // 2:
                    color = "red"
                else:
                    color = "brown"
            else:
                color = "brown" if i != len(line_candidates) // 2 else "red"
            
            name = f"pin_{i+1}"
            self.pins[name] = DetectedPin(
                position=(cand["cx"], cand["cy"]),
                bbox=(cand["x"], cand["y"], cand["w"], cand["h"]),
                color=color,
                state=PinState.STANDING,
                frames_present=0,
                last_seen_frame=self._frame_count
            )
            logger.info(f"  Pin '{name}': pos=({cand['cx']}, {cand['cy']}), "
                       f"color={color}, size={cand['w']}x{cand['h']}")
    
    def _find_pin_candidates(self, frame: np.ndarray) -> List[Dict]:
        """Find potential pin objects in the frame.
        
        Looks for non-green, vertical, small objects on the table surface.
        
        Args:
            frame: Current frame in RGB format
            
        Returns:
            List of candidate dicts with position and size info
        """
        h, w = frame.shape[:2]
        
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        # Create "not green" mask (pins are NOT green)
        green_mask = cv2.inRange(hsv, self.GREEN_LOWER, self.GREEN_UPPER)
        not_green_mask = cv2.bitwise_not(green_mask)
        
        # Also create specific pin color masks
        brown_mask = cv2.inRange(hsv, self.BROWN_LOWER, self.BROWN_UPPER)
        red_mask_1 = cv2.inRange(hsv, self.RED_LOWER_1, self.RED_UPPER_1)
        red_mask_2 = cv2.inRange(hsv, self.RED_LOWER_2, self.RED_UPPER_2)
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
        
        # Combine: pin = (brown OR red) AND (not green)
        pin_color_mask = cv2.bitwise_or(brown_mask, red_mask)
        pin_mask = cv2.bitwise_and(pin_color_mask, not_green_mask)
        
        # Focus on table area if bounds are known
        if self.table_bounds:
            # Only look in the middle vertical third of the table (pins are near center)
            tb = self.table_bounds
            table_h = tb["y_max"] - tb["y_min"]
            center_y_min = tb["y_min"] + int(table_h * 0.25)
            center_y_max = tb["y_min"] + int(table_h * 0.75)
            
            # Mask out areas outside the center band
            region_mask = np.zeros_like(pin_mask)
            region_mask[center_y_min:center_y_max, tb["x_min"]:tb["x_max"]] = 255
            pin_mask = cv2.bitwise_and(pin_mask, region_mask)
        
        # Morphological cleanup
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 5))  # Favor vertical
        pin_mask = cv2.morphologyEx(pin_mask, cv2.MORPH_OPEN, kernel_v)
        pin_mask = cv2.morphologyEx(pin_mask, cv2.MORPH_CLOSE, kernel_v)
        
        # Find contours
        contours, _ = cv2.findContours(pin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            
            # Size filter
            if ch < self.MIN_PIN_HEIGHT or ch > self.MAX_PIN_HEIGHT:
                continue
            if cw < self.MIN_PIN_WIDTH or cw > self.MAX_PIN_WIDTH:
                continue
            
            # Aspect ratio filter (pins are taller than wide)
            aspect = ch / cw if cw > 0 else 0
            if aspect < self.MIN_ASPECT_RATIO or aspect > self.MAX_ASPECT_RATIO:
                continue
            
            # Area filter (not too small, not too large)
            area = cv2.contourArea(contour)
            if area < 50 or area > 3000:
                continue
            
            cx = x + cw // 2
            cy = y + ch // 2
            
            candidates.append({
                "x": x, "y": y, "w": cw, "h": ch,
                "cx": cx, "cy": cy,
                "area": area, "aspect": aspect
            })
        
        return candidates
    
    def _find_horizontal_line(self, candidates: List[Dict]) -> List[Dict]:
        """Find candidates that form a horizontal line.
        
        Pins are arranged in a single row, so their y-coordinates should be similar.
        
        Args:
            candidates: List of candidate dicts sorted by x
            
        Returns:
            Filtered list of candidates forming the best horizontal line
        """
        if len(candidates) < 3:
            return candidates
        
        # Group candidates by similar y-coordinate (within tolerance)
        y_tolerance = 30  # pixels
        
        best_line = []
        
        # Try each candidate as a reference y
        for ref in candidates:
            ref_y = ref["cy"]
            line = [c for c in candidates if abs(c["cy"] - ref_y) < y_tolerance]
            if len(line) > len(best_line):
                best_line = line
        
        # Sort by x position
        best_line.sort(key=lambda c: c["cx"])
        
        # Additional filter: pins should be roughly evenly spaced
        if len(best_line) >= 3:
            # Check spacing consistency
            spacings = []
            for i in range(1, len(best_line)):
                spacings.append(best_line[i]["cx"] - best_line[i-1]["cx"])
            
            if spacings:
                avg_spacing = sum(spacings) / len(spacings)
                # Keep only pins with reasonable spacing (within 2x of average)
                if avg_spacing > 0:
                    filtered = [best_line[0]]
                    for i in range(1, len(best_line)):
                        spacing = best_line[i]["cx"] - best_line[i-1]["cx"]
                        if spacing < avg_spacing * 2.5:
                            filtered.append(best_line[i])
                    best_line = filtered
        
        return best_line
    
    def _update_pin_states(self, current_detections: List[Dict], frame_id: int) -> List[Dict]:
        """Update pin states based on current detections.
        
        For each known pin, check if there's still a detection near its position.
        If not, it might be knocked down.
        
        Args:
            current_detections: Current frame's pin candidates
            frame_id: Current frame number
            
        Returns:
            List of state change events
        """
        events = []
        match_radius = 30  # pixels — how close a detection must be to match a pin
        
        for name, pin in self.pins.items():
            # Find closest detection to this pin's position
            px, py = pin.position
            closest_dist = float('inf')
            
            for det in current_detections:
                dist = ((det["cx"] - px) ** 2 + (det["cy"] - py) ** 2) ** 0.5
                if dist < closest_dist:
                    closest_dist = dist
            
            pin_found = closest_dist < match_radius
            
            if pin_found:
                # Pin is visible at its position
                pin.last_seen_frame = frame_id
                
                if pin.state == PinState.KNOCKED:
                    pin.frames_present += 1
                    pin.frames_missing = 0
                    
                    if pin.frames_present >= self.FRAMES_TO_CONFIRM_RESET:
                        # Pin has been reset!
                        pin.state = PinState.STANDING
                        pin.frames_present = 0
                        events.append({
                            "pin_name": name,
                            "old_state": "knocked",
                            "new_state": "standing",
                            "frame_id": frame_id,
                            "event_type": "pin_reset"
                        })
                        logger.info(f"Pin '{name}' RESET (visszaállítva) at frame {frame_id}")
                else:
                    pin.state = PinState.STANDING
                    pin.frames_missing = 0
                    pin.frames_present = 0
            else:
                # Pin is NOT visible at its position
                if pin.state == PinState.STANDING:
                    pin.frames_missing += 1
                    pin.frames_present = 0
                    
                    if pin.frames_missing >= self.FRAMES_TO_CONFIRM_KNOCKED:
                        # Pin has been knocked down!
                        pin.state = PinState.KNOCKED
                        pin.frames_missing = 0
                        events.append({
                            "pin_name": name,
                            "old_state": "standing",
                            "new_state": "knocked",
                            "frame_id": frame_id,
                            "event_type": "pin_knockdown"
                        })
                        logger.info(f"Pin '{name}' ELBORULT at frame {frame_id}")
                elif pin.state == PinState.KNOCKED:
                    pin.frames_present = 0
        
        return events
    
    def _refresh_standing_pins(self, frame: np.ndarray) -> None:
        """Periodically refresh positions of standing pins.
        
        Handles slight camera drift or pin position changes after reset.
        
        Args:
            frame: Current frame in RGB format
        """
        current_detections = self._find_pin_candidates(frame)
        match_radius = 40
        
        for name, pin in self.pins.items():
            if pin.state != PinState.STANDING:
                continue
            
            # Find closest detection and update position slightly
            px, py = pin.position
            for det in current_detections:
                dist = ((det["cx"] - px) ** 2 + (det["cy"] - py) ** 2) ** 0.5
                if dist < match_radius:
                    # Smooth position update (80% old, 20% new)
                    new_x = int(0.8 * px + 0.2 * det["cx"])
                    new_y = int(0.8 * py + 0.2 * det["cy"])
                    pin.position = (new_x, new_y)
                    pin.bbox = (det["x"], det["y"], det["w"], det["h"])
                    break
    
    def get_standing_pins(self) -> List[str]:
        """Get names of currently standing pins."""
        return [name for name, pin in self.pins.items() if pin.state == PinState.STANDING]
    
    def get_knocked_pins(self) -> List[str]:
        """Get names of currently knocked down pins."""
        return [name for name, pin in self.pins.items() if pin.state == PinState.KNOCKED]
    
    @property
    def knocked_count(self) -> int:
        """Number of currently knocked down pins."""
        return len(self.get_knocked_pins())
    
    @property
    def standing_count(self) -> int:
        """Number of currently standing pins."""
        return len(self.get_standing_pins())
