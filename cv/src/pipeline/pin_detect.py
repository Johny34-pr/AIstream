"""Pin (bábu/fa) detector for Magyar Bábus Biliárd.

Automatically detects standing pins on the billiard table and tracks
knockdowns and resets according to Hungarian 5-pin billiards rules:
- 5 pins arranged in a single horizontal row near the center of the table
- Point values in order (left to right): 2 - 3 - 5 - 3 - 2
- Colors in order: white/light-brown, white/light-brown, red (middle), white/light-brown, white/light-brown
- Knocking down a pin awards its point value (2, 3, or 5 points)
- Knocked-down pins are subsequently reset by the referee/player
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# Standard Magyar Bábus Biliárd 5-pin row specification (left to right)
PIN_NAMES: Tuple[str, ...] = ("pin_1", "pin_2", "pin_3", "pin_4", "pin_5")
PIN_VALUES: Tuple[int, ...] = (2, 3, 5, 3, 2)
PIN_COLORS: Tuple[str, ...] = ("white", "white", "red", "white", "white")

PIN_VALUE_BY_NAME: Dict[str, int] = dict(zip(PIN_NAMES, PIN_VALUES))
PIN_COLOR_BY_NAME: Dict[str, str] = dict(zip(PIN_NAMES, PIN_COLORS))


def get_pin_value_for_index(index: int, total: int = 5) -> int:
    """Return the Hungarian pin billiards point value for a pin at `index` in a row of `total` pins."""
    if total == 5 and 0 <= index < 5:
        return PIN_VALUES[index]
    if total > 0 and index == total // 2:
        return 5
    if total >= 3 and (index == 0 or index == total - 1):
        return 2
    return 3


def get_pin_color_for_index(index: int, total: int = 5) -> str:
    """Return the standard pin color ('red' for middle pin, 'white' for outer pins)."""
    if total > 0 and index == total // 2:
        return "red"
    return "white"


class PinState(Enum):
    """State of a single pin."""
    STANDING = "standing"
    KNOCKED = "knocked"
    UNKNOWN = "unknown"


@dataclass
class DetectedPin:
    """A detected pin with its Hungarian 5-pin billiards properties."""
    position: Tuple[int, int]          # Center position (cx, cy)
    bbox: Tuple[int, int, int, int]    # Bounding box (x, y, w, h)
    color: str                         # "white" (fehér/világosbarna) or "red" (piros)
    value: int = 2                     # Point value: 2, 3, or 5 (in order 2-3-5-3-2)
    pin_index: int = 0                 # 0-based index from left to right (0..4)
    state: PinState = PinState.STANDING
    frames_missing: int = 0
    frames_present: int = 0
    last_seen_frame: int = 0


class PinDetector:
    """Automatically detects and tracks pins in Magyar Bábus Biliárd.

    Detects the 5 pins in a single horizontal row (values 2-3-5-3-2,
    outer 4 white/light-brown, middle 1 red), monitors their vertical
    standing shafts frame-by-frame to detect knockdowns and resets,
    and filters out temporary ball passes and player/referee occlusions.
    """

    # HSV ranges for pin colors (used alongside cloth-adaptive color distance)
    # White / light-brown outer pins
    WHITE_LOWER = np.array([0, 0, 145])
    WHITE_UPPER = np.array([179, 95, 255])

    BROWN_LOWER = np.array([5, 20, 50])
    BROWN_UPPER = np.array([38, 220, 255])

    # Red middle pin (wraps around 0/180 in HSV, plus darker red under cyan table reflection)
    RED_LOWER_1 = np.array([0, 60, 50])
    RED_UPPER_1 = np.array([15, 255, 255])
    RED_LOWER_2 = np.array([155, 60, 50])
    RED_UPPER_2 = np.array([179, 255, 255])
    DARK_RED_LOWER = np.array([105, 30, 60])
    DARK_RED_UPPER = np.array([165, 200, 185])

    # Green / blue-green (teal) table cloth HSV range
    GREEN_LOWER = np.array([30, 40, 40])
    GREEN_UPPER = np.array([102, 255, 255])

    # Euclidean RGB distance threshold from median cloth color
    CLOTH_DIFF_THRESHOLD = 46.0

    # Pin shape constraints
    MIN_PIN_HEIGHT = 15       # Minimum height in pixels
    MAX_PIN_HEIGHT = 120      # Maximum height in pixels
    MIN_PIN_WIDTH = 4         # Minimum width in pixels
    MAX_PIN_WIDTH = 35        # Maximum width in pixels
    MIN_ASPECT_RATIO = 1.25   # Standing pins are taller than wide
    MAX_ASPECT_RATIO = 8.0

    # State change confirmation thresholds
    FRAMES_TO_CONFIRM_KNOCKED = 8   # Consecutive missing frames to confirm knockdown
    FRAMES_TO_CONFIRM_RESET = 10    # Consecutive standing frames to confirm reset

    # Fraction of pin-row ROI differing from cloth above which player/referee occlusion is assumed
    OCCLUSION_FRACTION_THRESHOLD = 0.30

    # How often to refresh standing pin positions
    FULL_DETECT_INTERVAL = 60

    def __init__(self, pins_config: Optional[List[Dict]] = None, table_bounds: Optional[Dict[str, int]] = None) -> None:
        """Initialize the pin detector.

        Args:
            pins_config: Optional pre-configured pin list
            table_bounds: Table boundary dict (x_min, x_max, y_min, y_max)
        """
        self.pins_config = pins_config or []
        self.table_bounds = table_bounds
        self.pins: Dict[str, DetectedPin] = {}
        self._frame_count = 0
        self._initialized = False
        self._initial_pin_count = 0
        self._ref_felt_rgb: Optional[np.ndarray] = None
        self._pin_row_roi: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3))

        logger.info("PinDetector initialized (Magyar Bábus Biliárd: 2-3-5-3-2, white-white-red-white-white)")

    def update(self, frame: np.ndarray, frame_id: int = 0) -> List[Dict]:
        """Update pin states based on current frame.

        On early frames: auto-detects the 5-pin row and assigns 2-3-5-3-2 values.
        On subsequent frames: monitors each pin for knockdown or reset.

        Args:
            frame: Current frame in RGB format
            frame_id: Current frame number

        Returns:
            List of state change event dicts
        """
        self._frame_count = frame_id
        events: List[Dict] = []

        if frame is None or frame.size == 0:
            return events

        # Phase 1: Initial detection
        if not self._initialized:
            if frame_id >= 1:
                self._auto_detect_pins(frame)
                if self.pins:
                    self._initialized = True
                    self._initial_pin_count = len(self.pins)
                    logger.info(
                        f"Auto-detected {len(self.pins)} pins: "
                        + ", ".join(
                            f"{n}(val={p.value}, col={p.color}, pos={p.position})"
                            for n, p in self.pins.items()
                        )
                    )
            return events

        # Ensure reference cloth RGB and row ROI are cached if pins were populated externally
        if self._ref_felt_rgb is None and self.pins:
            sx1, sy1, sx2, sy2 = self._get_search_region(frame.shape)
            search_roi = frame[sy1:sy2:4, sx1:sx2:4]
            if search_roi.size > 0:
                self._ref_felt_rgb = np.median(search_roi.astype(np.float32), axis=(0, 1))
        if self._pin_row_roi is None and self.pins:
            self._update_pin_row_roi(frame.shape)

        # Phase 2: Check for large player/referee occlusion over the pin row
        if self._is_pin_area_occluded(frame):
            logger.debug(f"Frame {frame_id}: Pin area occluded by player/referee, holding pin states")
            return events

        # Phase 3: Monitor pin states (standing vs knocked down)
        # Only run full candidate search on periodic position refresh frames (or if ref felt is unavailable);
        # on regular frames, shaft monitoring inspects only the 5 pin shaft patches (~0.25ms at 1080p)
        need_candidates = (frame_id % self.FULL_DETECT_INTERVAL == 0) or (self._ref_felt_rgb is None)
        current_detections = self._find_pin_candidates(frame) if need_candidates else []
        events = self._update_pin_states(frame, current_detections, frame_id)

        # Periodic position refresh for standing pins
        if frame_id % self.FULL_DETECT_INTERVAL == 0:
            self._refresh_standing_pins(frame, current_detections)

        return events

    def _get_search_region(self, frame_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
        """Return (sx1, sy1, sx2, sy2) search box for the center pin row."""
        h, w = frame_shape[:2]
        if self.table_bounds:
            tb = self.table_bounds
            tw = tb.get("x_max", w) - tb.get("x_min", 0)
            th = tb.get("y_max", h) - tb.get("y_min", 0)
            if tw > 100 and th > 80:
                sx1 = max(0, int(tb["x_min"] + tw * 0.20))
                sx2 = min(w, int(tb["x_min"] + tw * 0.80))
                sy1 = max(0, int(tb["y_min"] + th * 0.20))
                sy2 = min(h, int(tb["y_min"] + th * 0.78))
                return sx1, sy1, sx2, sy2
        return int(w * 0.15), int(h * 0.20), int(w * 0.85), int(h * 0.85)

    @staticmethod
    def _compute_red_score(mean_rgb: Tuple[float, float, float]) -> float:
        """Compute a relative redness score from mean RGB.

        The middle red pin has much higher R-G and lower G than the 4
        white/light-brown pins both in direct lighting and under cyan/green
        table cloth reflection.
        """
        r, g, _ = mean_rgb
        return float((r - g) - 0.5 * g)

    @staticmethod
    def _classify_single_pin_color(
        mean_rgb: Tuple[float, float, float],
        felt_rgb: Optional[np.ndarray] = None,
    ) -> str:
        """Classify a single pin candidate as 'red' or 'white' (white/light-brown)."""
        r, g, b = mean_rgb
        # Direct red (e.g., synthetic frames or warm lighting)
        if r - g > 25 and r > 80:
            return "red"
        # Red pin under strong cyan/green table reflection (absorbs green -> much lower G than felt & white pins)
        if felt_rgb is not None:
            felt_r, felt_g, _ = float(felt_rgb[0]), float(felt_rgb[1]), float(felt_rgb[2])
            if g < felt_g - 35 and (r - g) > (felt_r - felt_g) + 50 and g < 165:
                return "red"
        return "white"

    def _auto_detect_pins(self, frame: np.ndarray) -> None:
        """Automatically detect the 5 pins in a horizontal row and assign 2-3-5-3-2 values."""
        candidates = self._find_pin_candidates(frame)

        if len(candidates) < 3:
            logger.debug(f"Only {len(candidates)} pin candidates found, waiting...")
            return

        candidates.sort(key=lambda c: c["cx"])
        line_candidates = self._find_horizontal_line(candidates)

        if len(line_candidates) < 3:
            logger.debug("Could not find horizontal line of pins")
            return

        # Store reference cloth RGB and row ROI for occlusion & shaft monitoring
        sx1, sy1, sx2, sy2 = self._get_search_region(frame.shape)
        search_roi = frame[sy1:sy2:4, sx1:sx2:4]
        if search_roi.size > 0:
            self._ref_felt_rgb = np.median(search_roi.astype(np.float32), axis=(0, 1))

        n = len(line_candidates)
        # Determine which pin is the middle red pin
        # In Hungarian 5-pin billiards, the middle pin (index n // 2) is red (value 5)
        # and the remaining pins are white/light-brown (values 2, 3, ..., 3, 2).
        self.pins.clear()
        for i, cand in enumerate(line_candidates):
            value = get_pin_value_for_index(i, n)
            color = get_pin_color_for_index(i, n)

            name = f"pin_{i + 1}"
            self.pins[name] = DetectedPin(
                position=(int(cand["cx"]), int(cand["cy"])),
                bbox=(int(cand["x"]), int(cand["y"]), int(cand["w"]), int(cand["h"])),
                color=color,
                value=value,
                pin_index=i,
                state=PinState.STANDING,
                frames_present=0,
                frames_missing=0,
                last_seen_frame=self._frame_count,
            )
            logger.info(
                f"  Pin '{name}': pos=({cand['cx']}, {cand['cy']}), "
                f"value={value}, color={color}, size={cand['w']}x{cand['h']}"
            )

        self._update_pin_row_roi(frame.shape)

    def _update_pin_row_roi(self, frame_shape: Tuple[int, ...]) -> None:
        """Compute the bounding ROI around the entire pin row for occlusion checks."""
        if not self.pins:
            self._pin_row_roi = None
            return
        h, w = frame_shape[:2]
        xs = [p.bbox[0] for p in self.pins.values()]
        xe = [p.bbox[0] + p.bbox[2] for p in self.pins.values()]
        ys = [p.bbox[1] for p in self.pins.values()]
        ye = [p.bbox[1] + p.bbox[3] for p in self.pins.values()]

        x1 = max(0, min(xs) - 25)
        x2 = min(w, max(xe) + 25)
        y1 = max(0, min(ys) - 16)
        y2 = min(h, max(ye) + 18)
        self._pin_row_roi = (x1, y1, x2, y2)

    def _find_pin_candidates(self, frame: np.ndarray) -> List[Dict]:
        """Find potential standing pin objects in the frame.

        Combines cloth-adaptive RGB color distance with HSV pin color masks
        inside the central table area, then filters by vertical pin geometry.
        """
        if self._initialized and self._pin_row_roi is not None:
            sx1, sy1, sx2, sy2 = self._pin_row_roi
        else:
            sx1, sy1, sx2, sy2 = self._get_search_region(frame.shape)
        roi_rgb = frame[sy1:sy2, sx1:sx2]
        if roi_rgb.size == 0:
            return []

        roi_f = roi_rgb.astype(np.float32)
        if self._ref_felt_rgb is not None:
            felt_rgb = self._ref_felt_rgb
        else:
            sub_f = roi_f[::4, ::4] if (roi_f.shape[0] >= 16 and roi_f.shape[1] >= 16) else roi_f
            felt_rgb = np.median(sub_f, axis=(0, 1))

        # 1. Cloth-adaptive color distance mask (works on both real teal/green felt and synthetic tables)
        if felt_rgb.max() > 20:
            diff = np.linalg.norm(roi_f - felt_rgb, axis=2)
            diff_mask = (diff > self.CLOTH_DIFF_THRESHOLD).astype(np.uint8) * 255
        else:
            diff_mask = np.zeros(roi_rgb.shape[:2], dtype=np.uint8)

        # 2. Explicit HSV mask for white/light-brown and red pins (helps when background contrast is low)
        if np.count_nonzero(diff_mask) >= 100:
            pin_mask = diff_mask
        else:
            hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
            green_mask = cv2.inRange(hsv, self.GREEN_LOWER, self.GREEN_UPPER)
            not_green_mask = cv2.bitwise_not(green_mask)

            white_mask = cv2.inRange(hsv, self.WHITE_LOWER, self.WHITE_UPPER)
            brown_mask = cv2.inRange(hsv, self.BROWN_LOWER, self.BROWN_UPPER)
            red_mask_1 = cv2.inRange(hsv, self.RED_LOWER_1, self.RED_UPPER_1)
            red_mask_2 = cv2.inRange(hsv, self.RED_LOWER_2, self.RED_UPPER_2)
            dark_red_mask = cv2.inRange(hsv, self.DARK_RED_LOWER, self.DARK_RED_UPPER)

            hsv_pin_mask = cv2.bitwise_or(white_mask, brown_mask)
            cv2.bitwise_or(hsv_pin_mask, red_mask_1, dst=hsv_pin_mask)
            cv2.bitwise_or(hsv_pin_mask, red_mask_2, dst=hsv_pin_mask)
            cv2.bitwise_or(hsv_pin_mask, dark_red_mask, dst=hsv_pin_mask)
            cv2.bitwise_and(hsv_pin_mask, not_green_mask, dst=hsv_pin_mask)
            pin_mask = cv2.bitwise_or(diff_mask, hsv_pin_mask)

        # Light vertical opening to remove 1-pixel speckle without merging adjacent pins horizontally
        cv2.morphologyEx(pin_mask, cv2.MORPH_OPEN, self._kernel_open, dst=pin_mask)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pin_mask)

        candidates: List[Dict] = []
        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]

            if ch < self.MIN_PIN_HEIGHT or ch > self.MAX_PIN_HEIGHT:
                continue
            if cw < self.MIN_PIN_WIDTH or cw > self.MAX_PIN_WIDTH:
                continue

            aspect = ch / cw if cw > 0 else 0.0
            if aspect < self.MIN_ASPECT_RATIO or aspect > self.MAX_ASPECT_RATIO:
                continue

            if area < 35 or area > 2500:
                continue

            comp_mask = labels[y : y + ch, x : x + cw] == i
            patch_rgb = roi_f[y : y + ch, x : x + cw]
            mean_rgb_arr = patch_rgb[comp_mask].mean(axis=0) if np.any(comp_mask) else np.zeros(3)
            mean_rgb = (float(mean_rgb_arr[0]), float(mean_rgb_arr[1]), float(mean_rgb_arr[2]))

            cx_local, cy_local = centroids[i]
            gx = int(sx1 + x)
            gy = int(sy1 + y)
            gcx = int(round(sx1 + cx_local))
            gcy = int(round(sy1 + cy_local))

            color = self._classify_single_pin_color(mean_rgb, felt_rgb)
            red_score = self._compute_red_score(mean_rgb)

            candidates.append({
                "x": gx,
                "y": gy,
                "w": int(cw),
                "h": int(ch),
                "cx": gcx,
                "cy": gcy,
                "area": int(area),
                "aspect": float(aspect),
                "color": color,
                "red_score": red_score,
                "mean_rgb": mean_rgb,
            })

        return candidates

    def _find_horizontal_line(self, candidates: List[Dict]) -> List[Dict]:
        """Find the 5-pin horizontal row (values 2-3-5-3-2, middle pin red).

        Groups candidates with aligned y-coordinates and uniform x-spacing.
        When more than 5 candidates lie on the line, selects the 5-pin window
        with the most uniform spacing and reddest center pin.
        """
        if len(candidates) < 3:
            return candidates

        y_tolerance = 25  # pixels

        best_line: List[Dict] = []
        for ref in candidates:
            ref_y = ref["cy"]
            line = [c for c in candidates if abs(c["cy"] - ref_y) <= y_tolerance]
            # Deduplicate candidates with nearly identical x (within 12px) by keeping taller one
            line.sort(key=lambda c: c["cx"])
            deduped: List[Dict] = []
            for c in line:
                if deduped and abs(c["cx"] - deduped[-1]["cx"]) < 12:
                    if c["h"] > deduped[-1]["h"]:
                        deduped[-1] = c
                else:
                    deduped.append(c)
            if len(deduped) > len(best_line):
                best_line = deduped

        if len(best_line) < 3:
            return best_line

        best_line.sort(key=lambda c: c["cx"])

        # Filter by spacing consistency
        spacings = [best_line[i]["cx"] - best_line[i - 1]["cx"] for i in range(1, len(best_line))]
        median_spacing = float(np.median(spacings)) if spacings else 0.0
        if median_spacing > 0:
            filtered = [best_line[0]]
            for i in range(1, len(best_line)):
                sp = best_line[i]["cx"] - filtered[-1]["cx"]
                if 0.4 * median_spacing <= sp <= 2.5 * median_spacing:
                    filtered.append(best_line[i])
            best_line = filtered

        # If more than 5 candidates remain, pick the best contiguous 5-pin group
        if len(best_line) > 5:
            best_window = best_line[:5]
            best_score = -float("inf")
            for start in range(len(best_line) - 4):
                window = best_line[start : start + 5]
                w_spacings = np.array([window[j]["cx"] - window[j - 1]["cx"] for j in range(1, 5)], dtype=np.float32)
                mean_sp = float(w_spacings.mean())
                if mean_sp <= 10:
                    continue
                regularity = -float(w_spacings.std() / mean_sp)
                # Middle pin (index 2) should have the highest red_score compared to outer 4
                mid_red = window[2].get("red_score", 0.0)
                outer_red = np.mean([window[j].get("red_score", 0.0) for j in (0, 1, 3, 4)])
                color_contrast = (mid_red - float(outer_red)) * 0.02
                score = regularity + color_contrast
                if score > best_score:
                    best_score = score
                    best_window = window
            best_line = best_window

        return best_line

    def _is_pin_area_occluded(self, frame: np.ndarray) -> bool:
        """Detect if a player or referee is leaning over and occluding the pin row."""
        if self._pin_row_roi is None or self._ref_felt_rgb is None:
            return False

        x1, y1, x2, y2 = self._pin_row_roi
        roi = frame[y1:y2:2, x1:x2:2]
        if roi.size == 0:
            return False

        diff = np.linalg.norm(roi.astype(np.float32) - self._ref_felt_rgb, axis=2)
        non_felt_fraction = float((diff > self.CLOTH_DIFF_THRESHOLD).mean())
        return non_felt_fraction > self.OCCLUSION_FRACTION_THRESHOLD

    def _is_pin_shaft_standing(self, frame: np.ndarray, pin: DetectedPin) -> bool:
        """Check whether the vertical shaft of `pin` is still visibly standing at its position.

        When a pin is knocked down, its upper/middle vertical shaft disappears
        (replaced by background cloth), even if the fallen pin lies horizontally
        near its base.
        """
        h, w = frame.shape[:2]
        bx, by, bw, bh = pin.bbox
        px, _ = pin.position

        # Inspect upper-middle 80% of the standing pin shaft
        y1 = max(0, by)
        y2 = min(h, by + max(8, int(bh * 0.80)))
        half_w = max(4, min(bw // 2, 7))
        x1 = max(0, px - half_w)
        x2 = min(w, px + half_w + 1)

        if y2 <= y1 or x2 <= x1:
            return False

        shaft_patch = frame[y1:y2, x1:x2].astype(np.float32)

        # Estimate local cloth color around the pin row
        felt_rgb = self._ref_felt_rgb
        if felt_rgb is None:
            sx1, sy1, sx2, sy2 = self._get_search_region(frame.shape)
            roi = frame[sy1:sy2, sx1:sx2]
            if roi.size == 0:
                return False
            felt_rgb = np.median(roi.astype(np.float32), axis=(0, 1))

        if felt_rgb.max() <= 20:
            # Synthetic dark background fallback
            return float(shaft_patch.mean()) > 30.0

        diff = np.linalg.norm(shaft_patch - felt_rgb, axis=2)
        shaft_fraction = float((diff > (self.CLOTH_DIFF_THRESHOLD - 2.0)).mean())
        return shaft_fraction >= 0.38

    def _update_pin_states(
        self,
        frame: np.ndarray,
        current_detections: List[Dict],
        frame_id: int,
    ) -> List[Dict]:
        """Update standing/knocked states for all tracked pins and emit events."""
        events: List[Dict] = []
        match_radius = 18.0  # pixels

        for name, pin in self.pins.items():
            px, py = pin.position
            closest_dist = float("inf")

            for det in current_detections:
                dist = ((det["cx"] - px) ** 2 + (det["cy"] - py) ** 2) ** 0.5
                if dist < closest_dist:
                    closest_dist = dist

            candidate_matched = closest_dist < match_radius
            shaft_standing = self._is_pin_shaft_standing(frame, pin)

            # A pin is standing if its vertical shaft is still present at its slot
            # (or a standing pin candidate matches its slot while shaft is present)
            pin_standing_now = shaft_standing or (candidate_matched and self._ref_felt_rgb is None)

            if pin_standing_now:
                pin.last_seen_frame = frame_id

                if pin.state == PinState.KNOCKED:
                    pin.frames_present += 1
                    pin.frames_missing = 0

                    if pin.frames_present >= self.FRAMES_TO_CONFIRM_RESET:
                        pin.state = PinState.STANDING
                        pin.frames_present = 0
                        events.append({
                            "pin_name": name,
                            "pin_value": pin.value,
                            "pin_color": pin.color,
                            "position": pin.position,
                            "old_state": "knocked",
                            "new_state": "standing",
                            "frame_id": frame_id,
                            "event_type": "pin_reset",
                        })
                        logger.info(
                            f"Pin '{name}' ({pin.value}p, {pin.color}) RESET (visszaállítva) at frame {frame_id}"
                        )
                else:
                    pin.state = PinState.STANDING
                    pin.frames_missing = 0
                    pin.frames_present = 0
            else:
                if pin.state == PinState.STANDING:
                    pin.frames_missing += 1
                    pin.frames_present = 0

                    if pin.frames_missing >= self.FRAMES_TO_CONFIRM_KNOCKED:
                        pin.state = PinState.KNOCKED
                        pin.frames_missing = 0
                        events.append({
                            "pin_name": name,
                            "pin_value": pin.value,
                            "pin_color": pin.color,
                            "position": pin.position,
                            "old_state": "standing",
                            "new_state": "knocked",
                            "frame_id": frame_id,
                            "event_type": "pin_knockdown",
                        })
                        logger.info(
                            f"Pin '{name}' ({pin.value}p, {pin.color}) ELBORULT at frame {frame_id}"
                        )
                elif pin.state == PinState.KNOCKED:
                    pin.frames_present = 0

        return events

    def _refresh_standing_pins(
        self,
        frame: np.ndarray,
        current_detections: Optional[List[Dict]] = None,
    ) -> None:
        """Periodically refine positions of standing pins to handle slight camera drift."""
        if current_detections is None:
            current_detections = self._find_pin_candidates(frame)
        match_radius = 20.0

        for name, pin in self.pins.items():
            if pin.state != PinState.STANDING:
                continue

            px, py = pin.position
            best_det = None
            best_dist = match_radius
            for det in current_detections:
                dist = ((det["cx"] - px) ** 2 + (det["cy"] - py) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_det = det

            if best_det is not None:
                new_x = int(round(0.85 * px + 0.15 * best_det["cx"]))
                new_y = int(round(0.85 * py + 0.15 * best_det["cy"]))
                pin.position = (new_x, new_y)

    def get_standing_pins(self) -> List[str]:
        """Get names of currently standing pins."""
        return [name for name, pin in self.pins.items() if pin.state == PinState.STANDING]

    def get_knocked_pins(self) -> List[str]:
        """Get names of currently knocked down pins."""
        return [name for name, pin in self.pins.items() if pin.state == PinState.KNOCKED]

    def get_knocked_points(self) -> int:
        """Total point value of currently knocked down pins (based on 2-3-5-3-2)."""
        return sum(pin.value for pin in self.pins.values() if pin.state == PinState.KNOCKED)

    def get_standing_points(self) -> int:
        """Total point value of currently standing pins (max 15 for 2+3+5+3+2)."""
        return sum(pin.value for pin in self.pins.values() if pin.state == PinState.STANDING)

    @property
    def knocked_count(self) -> int:
        """Number of currently knocked down pins."""
        return len(self.get_knocked_pins())

    @property
    def standing_count(self) -> int:
        """Number of currently standing pins."""
        return len(self.get_standing_pins())

    @property
    def knocked_points(self) -> int:
        """Total point value of currently knocked down pins."""
        return self.get_knocked_points()

    @property
    def standing_points(self) -> int:
        """Total point value of currently standing pins."""
        return self.get_standing_points()

    @property
    def knockdown_confirm_frames(self) -> int:
        """Consecutive missing frames required to confirm a pin knockdown."""
        return self.FRAMES_TO_CONFIRM_KNOCKED

    @property
    def reset_confirm_frames(self) -> int:
        """Consecutive standing frames required to confirm a pin reset."""
        return self.FRAMES_TO_CONFIRM_RESET
