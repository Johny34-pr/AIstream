import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from .pin_detect import PIN_COLOR_BY_NAME, PIN_VALUE_BY_NAME

logger = logging.getLogger(__name__)

# Magyarbiliárd (120-as játék szabályai, 21. & 29. Pontozás):
# Karambolért / piros golyó találatért járó pontszám (4 pont, lökésenként legfeljebb 1x, a lökő játékosnak)
RED_BALL_HIT_POINTS: int = 4
CAROM_POINTS: int = 4

# A kezdő játékos (1) a fehér golyóval, a másik játékos (2) a sárga golyóval lök
PLAYER_BY_BALL_COLOR: Dict[str, int] = {
    "white": 1,
    "yellow": 2,
}


@dataclass
class PinKnockdownEvent:
    """Represents a pin knockdown event (fabábu borítás) in Hungarian 5-pin billiards.
    
    The 5 pins are arranged in a horizontal row with values 2-3-5-3-2
    and colors white-white-red-white-white.
    
    Attributes:
        event_type: Event type identifier ("pin_knockdown")
        track_id: ID of the ball that knocked down the pin
        pin_name: Name of the knocked-down pin ("pin_1" .. "pin_5")
        position: Position of the pin (x, y)
        timestamp: Event timestamp in seconds
        frame_id: Frame number when event occurred
        pin_value: Point value of the pin (2, 3, or 5)
        pin_color: Color category of the pin ("white" or "red")
    """
    event_type: str = "pin_knockdown"
    track_id: int = 0
    pin_name: str = ""
    position: Tuple[float, float] = (0.0, 0.0)
    timestamp: float = 0.0
    frame_id: int = 0
    pin_value: int = 0
    pin_color: str = ""
    player: Optional[int] = None

    def __post_init__(self) -> None:
        if self.pin_value == 0 and self.pin_name:
            self.pin_value = PIN_VALUE_BY_NAME.get(self.pin_name, 2)
        if not self.pin_color and self.pin_name:
            self.pin_color = PIN_COLOR_BY_NAME.get(self.pin_name, "white")


@dataclass
class PocketEvent:
    """Represents a pocket event when a ball is pocketed (pool/snooker only).
    
    Attributes:
        event_type: Event type identifier ("pocket")
        track_id: ID of the pocketed ball track
        pocket_location: Name of the pocket (e.g., "corner_tl", "side_t")
        position: Position where the ball exited (x, y)
        timestamp: Event timestamp in seconds
        frame_id: Frame number when event occurred
    """
    event_type: str = "pocket"
    track_id: int = 0
    pocket_location: str = ""
    position: Tuple[float, float] = (0.0, 0.0)
    timestamp: float = 0.0
    frame_id: int = 0


@dataclass
class CollisionEvent:
    """Represents a collision event between two balls.
    
    In Hungarian 5-pin billiards (Magyarbiliárd - 120-as játék), hitting the
    red ball (karambol) awards 4 points (at most once per shot).
    
    Attributes:
        event_type: Event type identifier ("collision")
        track_id_1: ID of the first ball track
        track_id_2: ID of the second ball track
        position: Position where collision occurred (x, y)
        timestamp: Event timestamp in seconds
        frame_id: Frame number when event occurred
        ball_1_color: Color name of the first ball ("white", "yellow", "red", or "")
        ball_2_color: Color name of the second ball ("white", "yellow", "red", or "")
        is_red_ball_hit: True if the collision involves the red ball (karambol)
        points: Points awarded for this collision (4 for red ball hit, 0 otherwise)
    """
    event_type: str = "collision"
    track_id_1: int = 0
    track_id_2: int = 0
    position: Tuple[float, float] = (0.0, 0.0)
    timestamp: float = 0.0
    frame_id: int = 0
    ball_1_color: str = ""
    ball_2_color: str = ""
    is_red_ball_hit: Optional[bool] = None  # type: ignore[assignment]
    points: Optional[int] = None  # type: ignore[assignment]
    player: Optional[int] = None
    cue_ball_color: str = ""
    is_foul: bool = False
    foul_reason: str = ""

    def __post_init__(self) -> None:
        if self.is_red_ball_hit is None:
            self.is_red_ball_hit = (self.ball_1_color == "red" or self.ball_2_color == "red")
        if self.points is None:
            self.points = RED_BALL_HIT_POINTS if self.is_red_ball_hit else 0
        if self.is_red_ball_hit and self.player is None:
            if self.cue_ball_color in PLAYER_BY_BALL_COLOR:
                self.player = PLAYER_BY_BALL_COLOR[self.cue_ball_color]
            elif self.ball_1_color in PLAYER_BY_BALL_COLOR:
                self.player = PLAYER_BY_BALL_COLOR[self.ball_1_color]
            elif self.ball_2_color in PLAYER_BY_BALL_COLOR:
                self.player = PLAYER_BY_BALL_COLOR[self.ball_2_color]


class EventDetector:
    """Detects game events (pocketing, collisions) from tracked ball data.
    
    This class analyzes ball trajectories to identify when balls are pocketed
    or when collisions occur between balls. It uses table boundary configuration
    to determine pocket locations and playable area.
    """
    
    def __init__(self, table_bounds: Optional[Dict] = None) -> None:
        """Initialize the event detector with table boundary configuration.
        
        Args:
            table_bounds: Optional dictionary containing table configuration with:
                - bounds: Dict with x_min, x_max, y_min, y_max for playable area
                - pockets: List of pocket dicts (for pool/snooker)
                - pins: List of pin dicts with name, position [x, y], radius (for 5-pin)
                - game_type: "5pin" or "pool"
                - collision_threshold: Distance threshold for collision detection (pixels)
        """
        # Set default table bounds if not provided
        if table_bounds is None:
            table_bounds = {
                "bounds": {
                    "x_min": 100,
                    "x_max": 1180,
                    "y_min": 50,
                    "y_max": 670
                },
                "pockets": [
                    {"name": "corner_tl", "position": [100, 50], "radius": 40},
                    {"name": "corner_tr", "position": [1180, 50], "radius": 40},
                    {"name": "side_t", "position": [640, 50], "radius": 40},
                    {"name": "corner_bl", "position": [100, 670], "radius": 40},
                    {"name": "corner_br", "position": [1180, 670], "radius": 40},
                    {"name": "side_b", "position": [640, 670], "radius": 40},
                ],
                "pins": [],
                "game_type": "pool",
                "collision_threshold": 35.0
            }
        
        # Store table boundary configuration
        self.table_bounds = table_bounds["bounds"]
        self.pockets = table_bounds.get("pockets", [])
        self.pins = table_bounds.get("pins", [])
        # Auto-detect game type: if pockets are configured, use "pool"; otherwise "5pin"
        if "game_type" in table_bounds:
            self.game_type = table_bounds["game_type"]
        elif self.pockets:
            self.game_type = "pool"
        else:
            self.game_type = "5pin"
        self.collision_threshold = table_bounds.get("collision_threshold", 35.0)
        
        # Event history for duplicate suppression
        self.recent_collision_pairs: List[Tuple[int, int, int]] = []  # (track_id_1, track_id_2, frame_id)
        self.collision_history_length = 10  # Keep last 10 frames of collision history
        self.last_red_ball_hit_frame: Optional[int] = None
        self.red_hit_cooldown_frames: int = 60  # At most 1 scored red-ball carom (4 pts) per shot window

        # Shot & Striker state (Magyarbiliárd - 120-as játék:
        # 1 carom per shot, credited to the striker whose white/yellow ball was first hit by the cue stick)
        self.shot_active: bool = False
        self.shot_striker_player: Optional[int] = None
        self.shot_cue_ball_color: str = ""
        self.shot_target_ball_color: str = ""
        self.shot_target_contacted: bool = False
        self.shot_foul_red_first: bool = False
        self.shot_carom_scored: bool = False
        self.shot_stationary_frames: int = 0
        self.shot_start_frame: Optional[int] = None
        self.shot_start_speed_threshold: float = 2.0
        self.shot_rest_speed_threshold: float = 0.8
        self.shot_end_rest_frames: int = 10
        
        # Track exit tracking for false positive suppression (pool mode only)
        self.track_exit_frames: Dict[int, int] = {}  # track_id -> frames_outside_boundary
        self.min_exit_frames = 5  # Require 5+ consecutive frames outside boundary
        
        # Pin knockdown tracking (5-pin mode)
        # Track which pins have been knocked down and when
        self.knocked_down_pins: Dict[str, int] = {}  # pin_name -> frame_id when knocked down
        self.pin_proximity_history: Dict[str, List[Tuple[int, int]]] = {}  # pin_name -> [(track_id, frame_id)]
        self.pin_knockdown_threshold_frames = 3  # Ball must be near pin for 3+ frames
        
        logger.info(f"EventDetector initialized (game_type={self.game_type})")
        logger.info(f"Table bounds: x=[{self.table_bounds['x_min']}, {self.table_bounds['x_max']}], "
                   f"y=[{self.table_bounds['y_min']}, {self.table_bounds['y_max']}]")
        if self.game_type == "5pin":
            logger.info(f"Pins: {len(self.pins)} configured")
        else:
            logger.info(f"Pockets: {len(self.pockets)} configured")
        logger.info(f"Collision threshold: {self.collision_threshold} pixels")

    def reset_shot_state(self) -> None:
        """Reset per-shot striker and carom state when all balls have come to rest."""
        self.shot_active = False
        self.shot_striker_player = None
        self.shot_cue_ball_color = ""
        self.shot_target_ball_color = ""
        self.shot_target_contacted = False
        self.shot_foul_red_first = False
        self.shot_carom_scored = False
        self.shot_stationary_frames = 0
        self.shot_start_frame = None
        self.last_red_ball_hit_frame = None

    def _update_shot_state(self, active_tracks, frame_id: int) -> Dict[str, object]:
        """Track shot lifecycle, striker identity (white=P1, yellow=P2), and valid-shot state.

        Rules (Magyarbiliárd - 120-as játék szabályai, 21., 22.9, 24., 29.):
        - When the cue stick first strikes the white or yellow ball from rest, that ball
          becomes the cue ball (`shot_cue_ball_color`) and its owner (`1` for white,
          `2` for yellow) is the striker (`shot_striker_player`) for the entire shot.
        - For a valid shot (helyes lökés), the cue ball must contact the target ball
          (the opponent's ball) before touching the red ball (except on an opening break
          where only 2 balls are on the table).
        - At most 1 carom (+4 points) can be scored per shot, and it is always credited
          to `shot_striker_player` regardless of whether the cue ball or target ball
          subsequently contacts the red ball.
        """
        by_color: Dict[str, object] = {}
        speeds: Dict[str, float] = {}
        all_speeds: List[float] = []

        for t in active_tracks:
            vx, vy = getattr(t, "velocity", (0.0, 0.0))
            spd = (vx ** 2 + vy ** 2) ** 0.5
            all_speeds.append(spd)
            c = self._get_track_color(t)
            if c in ("white", "yellow", "red"):
                if c not in speeds or spd > speeds[c]:
                    by_color[c] = t
                    speeds[c] = spd

        all_at_rest = bool(active_tracks) and all(s < self.shot_rest_speed_threshold for s in all_speeds)
        all_exact_zero = bool(active_tracks) and all(s < 1e-4 for s in all_speeds)

        if self.shot_active:
            if all_at_rest:
                self.shot_stationary_frames += 1
                if self.shot_stationary_frames >= self.shot_end_rest_frames or (
                    all_exact_zero and self.shot_start_frame is not None and frame_id > self.shot_start_frame
                ):
                    self.reset_shot_state()
            else:
                self.shot_stationary_frames = 0

        if not self.shot_active:
            v_white = speeds.get("white", 0.0)
            v_yellow = speeds.get("yellow", 0.0)
            w_moving = v_white >= self.shot_start_speed_threshold
            y_moving = v_yellow >= self.shot_start_speed_threshold

            if w_moving or y_moving:
                if w_moving and not y_moving:
                    cue_color = "white"
                    target_color = "yellow"
                    target_contacted = ("yellow" not in by_color)
                elif y_moving and not w_moving:
                    cue_color = "yellow"
                    target_color = "white"
                    target_contacted = ("white" not in by_color)
                else:
                    # Both white and yellow are already moving when observation starts (mid-shot)
                    cue_color = "white"
                    target_color = "yellow"
                    target_contacted = True

                self.shot_active = True
                self.shot_cue_ball_color = cue_color
                self.shot_target_ball_color = target_color
                self.shot_striker_player = PLAYER_BY_BALL_COLOR[cue_color]
                self.shot_target_contacted = target_contacted
                self.shot_foul_red_first = False
                self.shot_carom_scored = False
                self.shot_stationary_frames = 0
                self.shot_start_frame = frame_id
                logger.info(
                    f"Shot started at frame {frame_id}: striker=Player {self.shot_striker_player} "
                    f"(cue_ball={cue_color}, target_ball={target_color})"
                )

        if self.shot_active and not self.shot_foul_red_first and not self.shot_target_contacted:
            # If the target ball is not on the table (opening break or 2-ball test), valid
            if self.shot_target_ball_color and self.shot_target_ball_color not in by_color:
                self.shot_target_contacted = True
            # If the target ball has been set in motion by the cue ball, target contact occurred
            elif speeds.get(self.shot_target_ball_color, 0.0) >= self.shot_start_speed_threshold:
                self.shot_target_contacted = True
            # Or if white and yellow balls are in physical contact (while red is not being hit simultaneously)
            elif "white" in by_color and "yellow" in by_color:
                wy_dist = self._compute_distance(by_color["white"].position, by_color["yellow"].position)
                if wy_dist <= self.collision_threshold * 1.35:
                    red_close_to_cue = False
                    if "red" in by_color and self.shot_cue_ball_color in by_color:
                        rc_dist = self._compute_distance(
                            by_color["red"].position, by_color[self.shot_cue_ball_color].position
                        )
                        red_close_to_cue = rc_dist < self.collision_threshold
                    if not red_close_to_cue:
                        self.shot_target_contacted = True

        return by_color

    def update(self, tracks, frame_id: int = 0, timestamp: float = 0.0):
        """Update event detector with current tracks and detect events.
        
        Args:
            tracks: List of Track objects from the current frame
            frame_id: Current frame number
            timestamp: Current timestamp in seconds
            
        Returns:
            List of Event objects (PinKnockdownEvent, PocketEvent, or CollisionEvent)
        """
        events = []
        active_tracks = [t for t in tracks if t.is_active and self._is_inside_table(t.position)]
        
        if self.game_type == "5pin":
            self._update_shot_state(active_tracks, frame_id)
            # 5-pin mode: detect pin knockdowns instead of pocket events
            pin_events = self._detect_pin_knockdowns(tracks, frame_id, timestamp)
            events.extend(pin_events)
        else:
            # Pool/snooker mode: detect pocket events
            pocket_events = self._detect_pocket_events(tracks, frame_id, timestamp)
            events.extend(pocket_events)
        
        # Detect collision events (common to all game types)
        collision_events = self._detect_collisions(tracks, frame_id, timestamp)
        events.extend(collision_events)
        
        # Clean up old collision history
        self._cleanup_collision_history(frame_id)
        
        return events
    
    def _detect_pin_knockdowns(self, tracks, frame_id: int, timestamp: float) -> List[PinKnockdownEvent]:
        """Detect pin knockdown events in 5-pin billiards.
        
        A pin knockdown is detected when a ball passes through or very close to
        a pin position with sufficient velocity (indicating it would knock the pin down).
        
        Args:
            tracks: List of Track objects
            frame_id: Current frame number
            timestamp: Current timestamp in seconds
            
        Returns:
            List of PinKnockdownEvent objects
        """
        events = []
        
        for track in tracks:
            if not track.is_active or not self._is_inside_table(track.position):
                continue
            
            # Check velocity — ball must be moving to knock down a pin
            vx, vy = track.velocity
            speed = (vx ** 2 + vy ** 2) ** 0.5
            if speed < 1.0:  # Ball must have some velocity
                continue
            
            # Check proximity to each pin
            for pin in self.pins:
                pin_name = pin["name"]
                
                # Skip already knocked-down pins
                if pin_name in self.knocked_down_pins:
                    continue
                
                px, py = pin["position"]
                pin_radius = pin.get("radius", 15)
                
                # Compute distance from ball to pin
                distance = ((track.position[0] - px) ** 2 + (track.position[1] - py) ** 2) ** 0.5
                
                # Ball is within pin knockdown range
                knockdown_range = pin_radius + 20  # pin radius + ball radius approximation
                if distance < knockdown_range:
                    # Track proximity history
                    if pin_name not in self.pin_proximity_history:
                        self.pin_proximity_history[pin_name] = []
                    self.pin_proximity_history[pin_name].append((track.track_id, frame_id))
                    
                    # Check if ball has been near this pin for enough frames
                    recent_proximity = [
                        (tid, fid) for tid, fid in self.pin_proximity_history[pin_name]
                        if frame_id - fid < self.pin_knockdown_threshold_frames
                    ]
                    
                    if len(recent_proximity) >= self.pin_knockdown_threshold_frames:
                        pin_value = int(pin.get("value", PIN_VALUE_BY_NAME.get(pin_name, 2)))
                        pin_color = str(pin.get("color", PIN_COLOR_BY_NAME.get(pin_name, "white")))
                        # Pin knocked down!
                        event = PinKnockdownEvent(
                            event_type="pin_knockdown",
                            track_id=track.track_id,
                            pin_name=pin_name,
                            position=(px, py),
                            timestamp=timestamp,
                            frame_id=frame_id,
                            pin_value=pin_value,
                            pin_color=pin_color,
                            player=self.shot_striker_player,
                        )
                        events.append(event)
                        
                        # Mark pin as knocked down
                        self.knocked_down_pins[pin_name] = frame_id
                        
                        logger.info(
                            f"Pin knockdown: pin={pin_name} (value={pin_value}, color={pin_color}), "
                            f"ball_track={track.track_id}, frame={frame_id}"
                        )
        
        return events
    
    def _is_inside_table(self, position: Tuple[float, float]) -> bool:
        """Check if a position is inside the table boundary.
        
        Args:
            position: (x, y) position to check
            
        Returns:
            True if position is inside table bounds, False otherwise
        """
        x, y = position
        return (self.table_bounds["x_min"] <= x <= self.table_bounds["x_max"] and
                self.table_bounds["y_min"] <= y <= self.table_bounds["y_max"])
    
    def _find_nearest_pocket(self, position: Tuple[float, float]) -> str:
        """Find the nearest pocket to a given position.
        
        Args:
            position: (x, y) position
            
        Returns:
            Name of the nearest pocket
        """
        x, y = position
        min_distance = float('inf')
        nearest_pocket = ""
        
        for pocket in self.pockets:
            px, py = pocket["position"]
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if distance < min_distance:
                min_distance = distance
                nearest_pocket = pocket["name"]
        
        return nearest_pocket
    
    def _is_velocity_toward_pocket(self, position: Tuple[float, float], 
                                   velocity: Tuple[float, float], 
                                   pocket_name: str) -> bool:
        """Check if velocity vector is directed toward a pocket.
        
        Args:
            position: Current position (x, y)
            velocity: Velocity vector (vx, vy)
            pocket_name: Name of the pocket to check
            
        Returns:
            True if velocity is directed toward pocket, False otherwise
        """
        # Find pocket position
        pocket_pos = None
        for pocket in self.pockets:
            if pocket["name"] == pocket_name:
                pocket_pos = pocket["position"]
                break
        
        if pocket_pos is None:
            return False
        
        # Compute direction vector from position to pocket
        px, py = pocket_pos
        x, y = position
        direction = (px - x, py - y)
        
        # Normalize direction vector
        direction_magnitude = (direction[0] ** 2 + direction[1] ** 2) ** 0.5
        if direction_magnitude < 1e-6:
            return True  # Already at pocket
        
        direction_normalized = (direction[0] / direction_magnitude, 
                               direction[1] / direction_magnitude)
        
        # Normalize velocity vector
        vx, vy = velocity
        velocity_magnitude = (vx ** 2 + vy ** 2) ** 0.5
        if velocity_magnitude < 1e-6:
            return False  # No velocity
        
        velocity_normalized = (vx / velocity_magnitude, vy / velocity_magnitude)
        
        # Compute dot product (cosine of angle between vectors)
        dot_product = (direction_normalized[0] * velocity_normalized[0] + 
                      direction_normalized[1] * velocity_normalized[1])
        
        # Consider velocity directed toward pocket if angle < 90 degrees (dot product > 0)
        # Use a threshold of 0.0 to allow any direction toward the pocket hemisphere
        return dot_product > 0.0
    
    def _detect_pocket_events(self, tracks, frame_id: int, timestamp: float) -> List[PocketEvent]:
        """Detect pocket events from current tracks.
        
        Args:
            tracks: List of Track objects
            frame_id: Current frame number
            timestamp: Current timestamp in seconds
            
        Returns:
            List of PocketEvent objects
        """
        events = []
        
        # Track which track IDs are currently active
        active_track_ids = {track.track_id for track in tracks if track.is_active}
        
        # Clean up exit tracking for tracks that no longer exist
        track_ids_to_remove = [tid for tid in self.track_exit_frames.keys() 
                               if tid not in active_track_ids]
        for tid in track_ids_to_remove:
            del self.track_exit_frames[tid]
        
        for track in tracks:
            if not track.is_active:
                continue
            
            # Check if track is outside table boundary
            is_inside = self._is_inside_table(track.position)
            
            if not is_inside:
                # Track is outside boundary - increment exit frame count
                if track.track_id not in self.track_exit_frames:
                    self.track_exit_frames[track.track_id] = 1
                else:
                    self.track_exit_frames[track.track_id] += 1
                
                # Check if track has been outside for enough frames (false positive suppression)
                if self.track_exit_frames[track.track_id] >= self.min_exit_frames:
                    # Determine nearest pocket
                    nearest_pocket = self._find_nearest_pocket(track.position)
                    
                    # Verify exit velocity is directed toward pocket
                    velocity_check = self._is_velocity_toward_pocket(
                        track.position, track.velocity, nearest_pocket
                    )
                    
                    if velocity_check:
                        # Generate pocket event
                        event = PocketEvent(
                            event_type="pocket",
                            track_id=track.track_id,
                            pocket_location=nearest_pocket,
                            position=track.position,
                            timestamp=timestamp,
                            frame_id=frame_id
                        )
                        events.append(event)
                        
                        # Mark track as inactive (will be handled by tracker)
                        track.is_active = False
                        
                        # Remove from exit tracking
                        if track.track_id in self.track_exit_frames:
                            del self.track_exit_frames[track.track_id]
                        
                        logger.info(f"Pocket event detected: track_id={track.track_id}, "
                                   f"pocket={nearest_pocket}, frame={frame_id}")
            else:
                # Track is inside boundary - reset exit frame count
                if track.track_id in self.track_exit_frames:
                    del self.track_exit_frames[track.track_id]
        
        return events

    def _detect_collisions(self, tracks, frame_id: int, timestamp: float) -> List[CollisionEvent]:
        """Detect collision events between tracked balls.
        
        Args:
            tracks: List of Track objects
            frame_id: Current frame number
            timestamp: Current timestamp in seconds
            
        Returns:
            List of CollisionEvent objects
        """
        collision_events = []
        
        # Get only active tracks inside the detected table area
        active_tracks = [t for t in tracks if t.is_active and self._is_inside_table(t.position)]
        
        # Check each pair of active tracks
        for i in range(len(active_tracks)):
            for j in range(i + 1, len(active_tracks)):
                track1 = active_tracks[i]
                track2 = active_tracks[j]
                
                # Compute Euclidean distance between track centers
                distance = self._compute_distance(track1.position, track2.position)
                c1 = self._get_track_color(track1)
                c2 = self._get_track_color(track2)
                if self.game_type == "5pin" and c1 and c2 and c1 == c2:
                    # In Magyarbiliárd there is only 1 ball of each color (white, yellow, red);
                    # two tracks of the same color cannot be two distinct balls colliding.
                    continue
                involves_red = (c1 == "red" or c2 == "red")
                
                # Check if distance is below collision threshold
                if distance < self.collision_threshold:
                    approaching = self._are_tracks_approaching(track1, track2)
                    # For red ball hits in 5-pin mode, also catch physical contact frame (distance <= 32px)
                    # when one of the balls is moving (>= 1.5 px/frame)
                    red_contact = False
                    if involves_red and self.game_type == "5pin" and distance <= 32.0:
                        v1_mag = (track1.velocity[0] ** 2 + track1.velocity[1] ** 2) ** 0.5
                        v2_mag = (track2.velocity[0] ** 2 + track2.velocity[1] ** 2) ** 0.5
                        red_contact = (v1_mag >= 1.5 or v2_mag >= 1.5)

                    if approaching or red_contact:
                        # Check if this collision was already detected recently
                        if not self._is_recent_collision(track1.track_id, track2.track_id, frame_id):
                            collision_position = self._compute_collision_position(track1.position, track2.position)

                            # Determine if this collision scores 4 points for a red ball hit (karambol)
                            score_red_hit = False
                            pts = 0
                            striker_player: Optional[int] = None
                            cue_color: str = self.shot_cue_ball_color

                            if self.game_type == "5pin" and {c1, c2} == {"white", "yellow"}:
                                if not self.shot_foul_red_first:
                                    self.shot_target_contacted = True

                            if involves_red:
                                other_color = c2 if c1 == "red" else c1
                                if self.game_type == "5pin":
                                    if not self.shot_active and other_color in PLAYER_BY_BALL_COLOR:
                                        self.shot_active = True
                                        self.shot_cue_ball_color = other_color
                                        self.shot_target_ball_color = (
                                            "yellow" if other_color == "white" else "white"
                                        )
                                        self.shot_striker_player = PLAYER_BY_BALL_COLOR[other_color]
                                        cue_color = other_color
                                        active_colors = {self._get_track_color(t) for t in active_tracks}
                                        self.shot_target_contacted = (
                                            self.shot_target_ball_color not in active_colors
                                        )

                                    foul_triggered = False
                                    foul_reason = ""
                                    if not self.shot_target_contacted:
                                        active_colors = {self._get_track_color(t) for t in active_tracks}
                                        if self.shot_target_ball_color and self.shot_target_ball_color in active_colors:
                                            # Foul: cue ball hit red ball FIRST before touching the target ball
                                            if not self.shot_foul_red_first:
                                                foul_triggered = True
                                                foul_reason = (
                                                    "Szabálytalan lökés: a lökőgolyó közvetlenül a piros golyót találta el "
                                                    "a célgolyó érintése előtt"
                                                )
                                                striker_player = (
                                                    self.shot_striker_player
                                                    or PLAYER_BY_BALL_COLOR.get(other_color, 1)
                                                )
                                            self.shot_foul_red_first = True
                                            logger.info(
                                                f"Invalid shot (foul): cue ball ({self.shot_cue_ball_color}) "
                                                f"hit red ball before target ball ({self.shot_target_ball_color}) "
                                                f"at frame {frame_id}"
                                            )
                                        else:
                                            self.shot_target_contacted = True

                                    if (
                                        self.shot_target_contacted
                                        and not self.shot_foul_red_first
                                        and not self.shot_carom_scored
                                        and (
                                            self.last_red_ball_hit_frame is None
                                            or abs(frame_id - self.last_red_ball_hit_frame) >= self.red_hit_cooldown_frames
                                        )
                                    ):
                                        score_red_hit = True
                                        pts = RED_BALL_HIT_POINTS
                                        self.shot_carom_scored = True
                                        self.last_red_ball_hit_frame = frame_id
                                        striker_player = (
                                            self.shot_striker_player
                                            or PLAYER_BY_BALL_COLOR.get(other_color, 1)
                                        )
                                        cue_color = self.shot_cue_ball_color or other_color
                                else:
                                    if (
                                        self.last_red_ball_hit_frame is None
                                        or abs(frame_id - self.last_red_ball_hit_frame) >= self.red_hit_cooldown_frames
                                    ):
                                        score_red_hit = True
                                        pts = RED_BALL_HIT_POINTS
                                        self.last_red_ball_hit_frame = frame_id
                                        striker_player = PLAYER_BY_BALL_COLOR.get(other_color, 1)
                                        cue_color = other_color

                            event = CollisionEvent(
                                event_type="collision",
                                track_id_1=track1.track_id,
                                track_id_2=track2.track_id,
                                position=collision_position,
                                timestamp=timestamp,
                                frame_id=frame_id,
                                ball_1_color=c1,
                                ball_2_color=c2,
                                is_red_ball_hit=score_red_hit,
                                points=pts,
                                player=striker_player,
                                cue_ball_color=cue_color,
                                is_foul=bool(locals().get("foul_triggered", False)),
                                foul_reason=str(locals().get("foul_reason", "")),
                            )
                            
                            collision_events.append(event)
                            
                            # Add to collision history for duplicate suppression
                            self.recent_collision_pairs.append((track1.track_id, track2.track_id, frame_id))
                            
                            if score_red_hit:
                                logger.info(
                                    f"Red ball hit (Karambol +{pts}p): tracks {track1.track_id} ({c1}) "
                                    f"and {track2.track_id} ({c2}) at frame {frame_id}, dist={distance:.1f}px"
                                )
                            else:
                                logger.debug(f"Collision detected: tracks {track1.track_id} and {track2.track_id} "
                                           f"at position {collision_position}, distance={distance:.1f}px")
        
        return collision_events

    @staticmethod
    def _get_track_color(track) -> str:
        """Return color name ('white', 'yellow', 'red', or '') of a track."""
        color = getattr(track, "color_name", "")
        if color:
            return str(color)
        cls_id = getattr(track, "class_id", None)
        if cls_id == 2:
            return "red"
        if cls_id == 1:
            return "yellow"
        return ""
    
    def _compute_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Compute Euclidean distance between two positions.
        
        Args:
            pos1: First position (x, y)
            pos2: Second position (x, y)
            
        Returns:
            Euclidean distance in pixels
        """
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return (dx * dx + dy * dy) ** 0.5
    
    def _are_tracks_approaching(self, track1, track2) -> bool:
        """Check if two tracks are approaching each other.
        
        Uses relative velocity to determine if tracks are moving toward each other.
        Computes dot product of relative velocity and relative position vectors.
        If the dot product is negative, the distance between tracks is decreasing.
        
        Args:
            track1: First Track object
            track2: Second Track object
            
        Returns:
            True if tracks are approaching, False otherwise
        """
        # Get velocity vectors
        v1 = track1.velocity
        v2 = track2.velocity
        
        # Get position vectors
        p1 = track1.position
        p2 = track2.position
        
        # Compute relative velocity: v1 - v2
        rel_velocity = (v1[0] - v2[0], v1[1] - v2[1])
        
        # Compute relative position: p1 - p2
        rel_position = (p1[0] - p2[0], p1[1] - p2[1])
        
        # Compute dot product
        dot_product = rel_velocity[0] * rel_position[0] + rel_velocity[1] * rel_position[1]
        
        # If both velocities are zero (stationary balls), consider it a collision
        velocity_magnitude = (v1[0]**2 + v1[1]**2 + v2[0]**2 + v2[1]**2) ** 0.5
        
        if velocity_magnitude < 0.1:  # Both balls essentially stationary
            return True
        
        # If dot product is negative, the distance is decreasing (approaching)
        return dot_product < 0
    
    def _is_recent_collision(self, track_id_1: int, track_id_2: int, current_frame: int) -> bool:
        """Check if a collision between two tracks was recently detected.
        
        Args:
            track_id_1: First track ID
            track_id_2: Second track ID
            current_frame: Current frame number
            
        Returns:
            True if collision was detected in recent history, False otherwise
        """
        # Check both orderings (track_id_1, track_id_2) and (track_id_2, track_id_1)
        for tid1, tid2, frame_id in self.recent_collision_pairs:
            if (tid1 == track_id_1 and tid2 == track_id_2) or (tid1 == track_id_2 and tid2 == track_id_1):
                # Check if collision is within history window
                if current_frame - frame_id < self.collision_history_length:
                    return True
        
        return False
    
    def _compute_collision_position(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> Tuple[float, float]:
        """Compute the collision position as the midpoint between two ball positions.
        
        Args:
            pos1: First ball position (x, y)
            pos2: Second ball position (x, y)
            
        Returns:
            Collision position (x, y) as midpoint
        """
        return ((pos1[0] + pos2[0]) / 2.0, (pos1[1] + pos2[1]) / 2.0)
    
    def _cleanup_collision_history(self, current_frame: int) -> None:
        """Remove old collision records from history.
        
        Args:
            current_frame: Current frame number
        """
        # Remove collisions older than history window
        self.recent_collision_pairs = [
            (tid1, tid2, frame_id)
            for tid1, tid2, frame_id in self.recent_collision_pairs
            if current_frame - frame_id < self.collision_history_length
        ]
