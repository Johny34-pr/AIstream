"""Synthetic test frame generator for CV pipeline validation.

Generates numpy array frames with circles drawn at known positions to simulate
billiard balls on a table. Used for testing detection, tracking, and event
detection without requiring real video data.

Usage:
    from cv.tests.fixtures.generate_test_frames import TestFrameGenerator

    generator = TestFrameGenerator()
    frame, ground_truth = generator.generate_frame(frame_id=1)
    sequence = generator.generate_sequence(num_frames=30)
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


# Ball colors (BGR format for OpenCV compatibility)
BALL_COLORS_BGR = {
    0: (255, 255, 255),   # Cue ball - white
    1: (0, 215, 255),     # Solid 1 - yellow
    2: (180, 50, 0),      # Solid 2 - blue
    3: (0, 0, 200),       # Solid 3 - red
    4: (128, 0, 128),     # Solid 4 - purple
    5: (0, 140, 255),     # Solid 5 - orange
    6: (0, 100, 0),       # Solid 6 - green
    7: (0, 0, 139),       # Solid 7 - maroon
    8: (0, 0, 0),         # Solid 8 - black (8-ball)
    9: (0, 215, 255),     # Stripe 9 - yellow stripe
    10: (180, 50, 0),     # Stripe 10 - blue stripe
    11: (0, 0, 200),      # Stripe 11 - red stripe
    12: (128, 0, 128),    # Stripe 12 - purple stripe
    13: (0, 140, 255),    # Stripe 13 - orange stripe
    14: (0, 100, 0),      # Stripe 14 - green stripe
    15: (0, 0, 139),      # Stripe 15 - maroon stripe
}

# Ball colors (RGB format)
BALL_COLORS_RGB = {
    0: (255, 255, 255),   # Cue ball - white
    1: (255, 215, 0),     # Solid 1 - yellow
    2: (0, 50, 180),      # Solid 2 - blue
    3: (200, 0, 0),       # Solid 3 - red
    4: (128, 0, 128),     # Solid 4 - purple
    5: (255, 140, 0),     # Solid 5 - orange
    6: (0, 100, 0),       # Solid 6 - green
    7: (139, 0, 0),       # Solid 7 - maroon
    8: (0, 0, 0),         # Solid 8 - black (8-ball)
    9: (255, 215, 0),     # Stripe 9 - yellow stripe
    10: (0, 50, 180),     # Stripe 10 - blue stripe
    11: (200, 0, 0),      # Stripe 11 - red stripe
    12: (128, 0, 128),    # Stripe 12 - purple stripe
    13: (255, 140, 0),    # Stripe 13 - orange stripe
    14: (0, 100, 0),      # Stripe 14 - green stripe
    15: (139, 0, 0),      # Stripe 15 - maroon stripe
}


@dataclass
class BallState:
    """State of a single ball in the simulation."""
    ball_number: int
    class_id: int  # 0=cue, 1=solid, 2=stripe
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: int = 20
    is_active: bool = True


@dataclass
class GroundTruthEntry:
    """Ground truth annotation for a single ball in a frame."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) top-left corner format
    class_id: int
    ball_number: int
    center: Tuple[float, float]


@dataclass
class FrameData:
    """Generated frame with its ground truth annotations."""
    frame: np.ndarray
    frame_id: int
    ground_truth: List[GroundTruthEntry]
    ball_states: List[BallState]


class TestFrameGenerator:
    """Generates synthetic billiard table frames for testing.

    Creates frames with circles drawn at known positions to simulate
    billiard balls. Supports generating single frames or sequences
    with ball motion for tracking tests.
    """

    # Default table dimensions
    DEFAULT_WIDTH = 1280
    DEFAULT_HEIGHT = 720
    TABLE_COLOR_RGB = (34, 139, 34)   # Forest green (table felt)
    TABLE_COLOR_BGR = (34, 139, 34)   # Same in BGR since R==B is not true here
    RAIL_COLOR_RGB = (101, 67, 33)    # Dark brown (rails)
    TABLE_BOUNDS = {"x_min": 100, "x_max": 1180, "y_min": 50, "y_max": 670}
    BALL_RADIUS = 20

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        color_space: str = "rgb",
    ):
        """Initialize the frame generator.

        Args:
            width: Frame width in pixels.
            height: Frame height in pixels.
            color_space: Output color space ("rgb" or "bgr").
        """
        self.width = width
        self.height = height
        self.color_space = color_space.lower()

    def _get_table_color(self) -> Tuple[int, int, int]:
        if self.color_space == "bgr":
            return self.TABLE_COLOR_BGR
        return self.TABLE_COLOR_RGB

    def _get_ball_color(self, ball_number: int) -> Tuple[int, int, int]:
        if self.color_space == "bgr":
            return BALL_COLORS_BGR.get(ball_number, (128, 128, 128))
        return BALL_COLORS_RGB.get(ball_number, (128, 128, 128))

    def _draw_table_background(self, frame: np.ndarray) -> None:
        """Draw the billiard table background with rails and felt."""
        # Fill with dark background (outside table)
        frame[:] = (40, 40, 40) if self.color_space == "rgb" else (40, 40, 40)

        bounds = self.TABLE_BOUNDS
        # Draw rail border
        rail_margin = 15
        if cv2 is not None:
            cv2.rectangle(
                frame,
                (bounds["x_min"] - rail_margin, bounds["y_min"] - rail_margin),
                (bounds["x_max"] + rail_margin, bounds["y_max"] + rail_margin),
                self.RAIL_COLOR_RGB if self.color_space == "rgb" else (33, 67, 101),
                -1,
            )
        else:
            # Fallback without OpenCV: fill rectangle region
            x1 = bounds["x_min"] - rail_margin
            y1 = bounds["y_min"] - rail_margin
            x2 = bounds["x_max"] + rail_margin
            y2 = bounds["y_max"] + rail_margin
            color = self.RAIL_COLOR_RGB if self.color_space == "rgb" else (33, 67, 101)
            frame[y1:y2, x1:x2] = color

        # Draw table felt (playable area)
        table_color = self._get_table_color()
        if cv2 is not None:
            cv2.rectangle(
                frame,
                (bounds["x_min"], bounds["y_min"]),
                (bounds["x_max"], bounds["y_max"]),
                table_color,
                -1,
            )
        else:
            frame[bounds["y_min"]:bounds["y_max"],
                  bounds["x_min"]:bounds["x_max"]] = table_color

    def _draw_pockets(self, frame: np.ndarray) -> None:
        """Draw pocket holes on the table."""
        pocket_positions = [
            (100, 50), (1180, 50), (640, 50),
            (100, 670), (1180, 670), (640, 670),
        ]
        pocket_color = (20, 20, 20)
        pocket_radius = 25

        for px, py in pocket_positions:
            if cv2 is not None:
                cv2.circle(frame, (px, py), pocket_radius, pocket_color, -1)
            else:
                # Simple circle approximation without OpenCV
                for dy in range(-pocket_radius, pocket_radius + 1):
                    for dx in range(-pocket_radius, pocket_radius + 1):
                        if dx * dx + dy * dy <= pocket_radius * pocket_radius:
                            ny, nx = py + dy, px + dx
                            if 0 <= ny < self.height and 0 <= nx < self.width:
                                frame[ny, nx] = pocket_color

    def _draw_ball(
        self, frame: np.ndarray, x: float, y: float, ball_number: int, radius: int = 20
    ) -> None:
        """Draw a single ball on the frame.

        Args:
            frame: Frame to draw on.
            x: Ball center x coordinate.
            y: Ball center y coordinate.
            ball_number: Ball number (0-15) for color selection.
            radius: Ball radius in pixels.
        """
        color = self._get_ball_color(ball_number)
        cx, cy = int(round(x)), int(round(y))

        if cv2 is not None:
            # Draw filled circle
            cv2.circle(frame, (cx, cy), radius, color, -1)
            # Draw highlight (small white circle for 3D effect)
            highlight_offset = radius // 3
            highlight_radius = radius // 4
            cv2.circle(
                frame,
                (cx - highlight_offset, cy - highlight_offset),
                highlight_radius,
                (220, 220, 220),
                -1,
            )
            # Draw outline
            cv2.circle(frame, (cx, cy), radius, (60, 60, 60), 1)
        else:
            # Fallback: draw circle pixel by pixel
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dx * dx + dy * dy <= radius * radius:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < self.height and 0 <= nx < self.width:
                            frame[ny, nx] = color

    def _ball_to_ground_truth(self, ball: BallState) -> GroundTruthEntry:
        """Convert a BallState to a GroundTruthEntry."""
        x = int(round(ball.x - ball.radius))
        y = int(round(ball.y - ball.radius))
        w = ball.radius * 2
        h = ball.radius * 2
        return GroundTruthEntry(
            bbox=(x, y, w, h),
            class_id=ball.class_id,
            ball_number=ball.ball_number,
            center=(ball.x, ball.y),
        )

    def generate_frame(
        self,
        ball_positions: List[BallState],
        frame_id: int = 0,
        draw_table: bool = True,
        draw_pockets: bool = True,
    ) -> FrameData:
        """Generate a single frame with balls at specified positions.

        Args:
            ball_positions: List of BallState objects defining ball positions.
            frame_id: Frame identifier number.
            draw_table: Whether to draw the table background.
            draw_pockets: Whether to draw pocket holes.

        Returns:
            FrameData with the generated frame and ground truth annotations.
        """
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        if draw_table:
            self._draw_table_background(frame)
        if draw_pockets:
            self._draw_pockets(frame)

        ground_truth = []
        for ball in ball_positions:
            if ball.is_active:
                self._draw_ball(frame, ball.x, ball.y, ball.ball_number, ball.radius)
                ground_truth.append(self._ball_to_ground_truth(ball))

        return FrameData(
            frame=frame,
            frame_id=frame_id,
            ground_truth=ground_truth,
            ball_states=list(ball_positions),
        )

    def generate_clear_view_frame(self, frame_id: int = 1) -> FrameData:
        """Generate frame matching labeled_frames.json frame_id=1 (clear view, 5 balls)."""
        balls = [
            BallState(ball_number=0, class_id=0, x=420, y=320),
            BallState(ball_number=1, class_id=1, x=620, y=220),
            BallState(ball_number=3, class_id=1, x=820, y=370),
            BallState(ball_number=9, class_id=2, x=520, y=470),
            BallState(ball_number=11, class_id=2, x=720, y=520),
        ]
        return self.generate_frame(balls, frame_id=frame_id)

    def generate_collision_frame(self, frame_id: int = 5) -> FrameData:
        """Generate frame with two balls very close (collision scenario)."""
        balls = [
            BallState(ball_number=0, class_id=0, x=420, y=370),
            BallState(ball_number=1, class_id=1, x=620, y=320),
            BallState(ball_number=2, class_id=1, x=650, y=320),  # Close to ball 1
            BallState(ball_number=10, class_id=2, x=820, y=470),
        ]
        return self.generate_frame(balls, frame_id=frame_id)

    def generate_pocket_frame(self, frame_id: int = 4) -> FrameData:
        """Generate frame with a ball near a pocket."""
        balls = [
            BallState(ball_number=0, class_id=0, x=420, y=380),
            BallState(ball_number=5, class_id=1, x=135, y=80),  # Near corner_tl
            BallState(ball_number=3, class_id=1, x=620, y=320),
            BallState(ball_number=12, class_id=2, x=920, y=520),
        ]
        return self.generate_frame(balls, frame_id=frame_id)

    def generate_occlusion_sequence(
        self, num_frames: int = 60, occluded_start: int = 15, occluded_end: int = 45
    ) -> List[FrameData]:
        """Generate a frame sequence simulating ball occlusion.

        A ball disappears between occluded_start and occluded_end frames,
        then reappears near its predicted position.

        Args:
            num_frames: Total number of frames to generate.
            occluded_start: Frame where ball becomes occluded.
            occluded_end: Frame where ball reappears.

        Returns:
            List of FrameData objects for the sequence.
        """
        frames = []
        # Ball moves from left to right at constant velocity
        ball_vx = 3.0
        ball_start_x = 300.0
        ball_y = 360.0

        for i in range(num_frames):
            ball_x = ball_start_x + ball_vx * i
            is_visible = i < occluded_start or i >= occluded_end

            balls = [
                BallState(ball_number=0, class_id=0, x=500, y=400),  # Stationary cue
                BallState(
                    ball_number=1,
                    class_id=1,
                    x=ball_x,
                    y=ball_y,
                    vx=ball_vx,
                    vy=0.0,
                    is_active=is_visible,
                ),
                BallState(ball_number=3, class_id=1, x=900, y=300),  # Stationary
            ]
            frames.append(self.generate_frame(balls, frame_id=i))

        return frames

    def generate_tracking_sequence(
        self, num_frames: int = 30, num_balls: int = 5
    ) -> List[FrameData]:
        """Generate a frame sequence with multiple balls moving for tracking tests.

        Balls move with constant velocity, bouncing off table boundaries.

        Args:
            num_frames: Number of frames to generate.
            num_balls: Number of balls in the scene.

        Returns:
            List of FrameData objects for the sequence.
        """
        bounds = self.TABLE_BOUNDS
        margin = self.BALL_RADIUS + 5

        # Initialize ball states with random-ish but deterministic positions
        np.random.seed(42)
        balls = []
        for i in range(num_balls):
            class_id = 0 if i == 0 else (1 if i <= 8 else 2)
            x = bounds["x_min"] + margin + (i + 1) * 150
            y = bounds["y_min"] + margin + (i + 1) * 80
            # Clamp to table bounds
            x = min(x, bounds["x_max"] - margin)
            y = min(y, bounds["y_max"] - margin)
            vx = np.random.uniform(-3, 3)
            vy = np.random.uniform(-3, 3)
            balls.append(
                BallState(
                    ball_number=i,
                    class_id=class_id,
                    x=float(x),
                    y=float(y),
                    vx=float(vx),
                    vy=float(vy),
                )
            )

        frames = []
        for frame_id in range(num_frames):
            # Update positions
            for ball in balls:
                ball.x += ball.vx
                ball.y += ball.vy

                # Bounce off walls
                if ball.x - ball.radius < bounds["x_min"]:
                    ball.x = bounds["x_min"] + ball.radius
                    ball.vx = abs(ball.vx)
                elif ball.x + ball.radius > bounds["x_max"]:
                    ball.x = bounds["x_max"] - ball.radius
                    ball.vx = -abs(ball.vx)

                if ball.y - ball.radius < bounds["y_min"]:
                    ball.y = bounds["y_min"] + ball.radius
                    ball.vy = abs(ball.vy)
                elif ball.y + ball.radius > bounds["y_max"]:
                    ball.y = bounds["y_max"] - ball.radius
                    ball.vy = -abs(ball.vy)

            # Generate frame with current ball positions
            frame_data = self.generate_frame(
                [BallState(
                    ball_number=b.ball_number,
                    class_id=b.class_id,
                    x=b.x,
                    y=b.y,
                    vx=b.vx,
                    vy=b.vy,
                ) for b in balls],
                frame_id=frame_id,
            )
            frames.append(frame_data)

        return frames

    def generate_pocket_event_sequence(
        self, num_frames: int = 30, pocket: str = "corner_tl"
    ) -> List[FrameData]:
        """Generate a sequence where a ball moves toward and enters a pocket.

        Args:
            num_frames: Number of frames to generate.
            pocket: Target pocket name.

        Returns:
            List of FrameData objects for the sequence.
        """
        # Pocket positions
        pocket_positions = {
            "corner_tl": (100, 50),
            "corner_tr": (1180, 50),
            "side_t": (640, 50),
            "corner_bl": (100, 670),
            "corner_br": (1180, 670),
            "side_b": (640, 670),
        }

        target = pocket_positions[pocket]
        # Ball starts at center and moves toward pocket
        start_x, start_y = 640.0, 360.0
        dx = (target[0] - start_x) / num_frames
        dy = (target[1] - start_y) / num_frames

        frames = []
        for i in range(num_frames):
            ball_x = start_x + dx * i
            ball_y = start_y + dy * i

            # Ball disappears when it reaches the pocket area
            pocket_radius = 40
            dist_to_pocket = math.sqrt(
                (ball_x - target[0]) ** 2 + (ball_y - target[1]) ** 2
            )
            is_active = dist_to_pocket > pocket_radius

            balls = [
                BallState(ball_number=0, class_id=0, x=400, y=400),  # Stationary cue
                BallState(
                    ball_number=5,
                    class_id=1,
                    x=ball_x,
                    y=ball_y,
                    vx=dx,
                    vy=dy,
                    is_active=is_active,
                ),
            ]
            frames.append(self.generate_frame(balls, frame_id=i))

        return frames

    def generate_collision_sequence(
        self, num_frames: int = 20
    ) -> List[FrameData]:
        """Generate a sequence where two balls collide.

        Ball 0 (cue) moves toward stationary ball 1.

        Args:
            num_frames: Number of frames to generate.

        Returns:
            List of FrameData objects for the sequence.
        """
        # Cue ball moves right toward stationary ball
        cue_start_x = 300.0
        cue_y = 360.0
        cue_vx = 10.0

        target_x = 600.0
        target_y = 360.0

        frames = []
        collision_frame = None

        for i in range(num_frames):
            cue_x = cue_start_x + cue_vx * i

            # Simple collision: when cue reaches target, transfer velocity
            distance = abs(cue_x - target_x)
            if distance <= self.BALL_RADIUS * 2 and collision_frame is None:
                collision_frame = i

            if collision_frame is not None and i >= collision_frame:
                # After collision: cue stops, target moves
                cue_x = target_x - self.BALL_RADIUS * 2
                actual_target_x = target_x + cue_vx * (i - collision_frame)
            else:
                actual_target_x = target_x

            balls = [
                BallState(
                    ball_number=0,
                    class_id=0,
                    x=cue_x,
                    y=cue_y,
                    vx=cue_vx if collision_frame is None or i < collision_frame else 0,
                    vy=0,
                ),
                BallState(
                    ball_number=1,
                    class_id=1,
                    x=actual_target_x,
                    y=target_y,
                    vx=0 if collision_frame is None or i < collision_frame else cue_vx,
                    vy=0,
                ),
                BallState(ball_number=3, class_id=1, x=800, y=500),  # Stationary
            ]
            frames.append(self.generate_frame(balls, frame_id=i))

        return frames


def load_labeled_frames() -> dict:
    """Load the labeled_frames.json fixture file.

    Returns:
        Parsed JSON dictionary with labeled frame data.
    """
    fixture_path = Path(__file__).parent / "labeled_frames.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_event_annotations() -> dict:
    """Load the event_annotations.json fixture file.

    Returns:
        Parsed JSON dictionary with event annotation data.
    """
    fixture_path = Path(__file__).parent / "event_annotations.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_frames_from_labeled_data() -> List[FrameData]:
    """Generate synthetic frames matching the labeled_frames.json ground truth.

    Creates frames with balls drawn at the exact positions specified in the
    labeled dataset, useful for testing detection accuracy.

    Returns:
        List of FrameData objects matching the labeled frames.
    """
    labeled = load_labeled_frames()
    generator = TestFrameGenerator()
    frames = []

    for frame_info in labeled["frames"]:
        ball_states = []
        for gt in frame_info["ground_truth"]:
            bbox = gt["bbox"]
            # Convert from (x, y, w, h) top-left to center coordinates
            cx = bbox[0] + bbox[2] / 2.0
            cy = bbox[1] + bbox[3] / 2.0
            radius = max(bbox[2], bbox[3]) // 2

            ball_states.append(
                BallState(
                    ball_number=gt["ball_number"],
                    class_id=gt["class_id"],
                    x=cx,
                    y=cy,
                    radius=radius,
                )
            )

        frame_data = generator.generate_frame(
            ball_states, frame_id=frame_info["frame_id"]
        )
        frames.append(frame_data)

    return frames
