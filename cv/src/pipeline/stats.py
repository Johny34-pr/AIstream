import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field

from .db import StatsDatabase
from .events import PocketEvent, CollisionEvent, PinKnockdownEvent, RED_BALL_HIT_POINTS
from .pin_detect import PIN_COLOR_BY_NAME, PIN_VALUE_BY_NAME

logger = logging.getLogger(__name__)


@dataclass
class MatchStats:
    """Match statistics data structure.
    
    Attributes:
        match_id: Unique match identifier
        start_time: Match start timestamp (seconds since epoch)
        balls_on_table: Current number of balls on the table
        pockets_count: Dictionary mapping player_id to pocket/score count
        pin_points: Dictionary mapping player_id to total pin points scored (2-3-5-3-2)
        pins_knocked: Dictionary mapping player_id to number of pins knocked down
        carom_points: Dictionary mapping player_id to points scored from red ball hits (4 pts each)
        red_ball_hits: Dictionary mapping player_id to number of red ball hits (karambol)
        shots_taken: Total number of shots taken
        avg_shot_duration: Average shot duration in seconds
        total_collisions: Total number of collisions detected
        current_player: Current player ID (1 or 2)
        pocketed_balls: List of track IDs that have been pocketed
    """
    match_id: str = ""
    start_time: float = 0.0
    balls_on_table: int = 16
    pockets_count: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    pin_points: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    pins_knocked: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    carom_points: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    red_ball_hits: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    fouls: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    shots_taken: int = 0
    avg_shot_duration: float = 0.0
    total_collisions: int = 0
    current_player: int = 1
    pocketed_balls: List[int] = field(default_factory=list)


class StatsEngine:
    """Statistics engine for computing and aggregating match statistics.
    
    This class processes events from the EventDetector and maintains match state
    including ball count, pocket count, shot tracking, and collision count.
    It can persist match metadata and summary to a JSON file.
    """
    
    def __init__(self, output_dir: Optional[str] = None) -> None:
        """Initialize the stats engine with default match state.
        
        Sets up initial match statistics with 16 balls (1 cue + 15 object balls),
        initializes player pocket counts, and prepares shot tracking variables.
        
        Args:
            output_dir: Optional directory path for persisting match summary JSON files.
                       If None, defaults to "data/processed".
        """
        # Initialize match statistics
        self.stats = MatchStats(
            match_id="",
            start_time=time.time(),
            balls_on_table=16,  # 1 cue ball + 15 object balls
            pockets_count={1: 0, 2: 0},  # Player 1 and Player 2
            shots_taken=0,
            avg_shot_duration=0.0,
            total_collisions=0,
            current_player=1,
            pocketed_balls=[]
        )
        
        # Shot tracking state
        self.shot_in_progress = False
        self.carom_scored_in_current_shot = False
        self.shot_start_time = 0.0
        self.shot_durations: List[float] = []
        self.frames_at_rest = 0
        self.rest_threshold = 30  # Frames required at rest to end shot
        self.velocity_threshold = 2.0  # Minimum velocity to consider ball in motion (pixels/frame)
        
        # Optional table bounds so shot detection only considers tracks inside the table
        self.table_bounds: Optional[Dict[str, float]] = None

        # Game type
        self.game_type = ""
        
        # Output directory for JSON and SQLite persistence
        self.output_dir = output_dir if output_dir else "data/processed"
        self._db: Optional[StatsDatabase] = None
        
        # Event log associated with current match
        self.event_log: List[Dict] = []
        
        logger.info("StatsEngine initialized")
        logger.info(f"Initial state: {self.stats.balls_on_table} balls on table, "
                   f"players: {list(self.stats.pockets_count.keys())}")
        logger.info(f"Output directory: {self.output_dir}")

    def update(self, events: List[Union[PocketEvent, CollisionEvent, PinKnockdownEvent]], tracks: Optional[List] = None) -> Dict:
        """Update statistics based on detected events and track data.
        
        Processes a list of events and updates match statistics accordingly:
        - Decrements ball count on pocket events
        - Increments player pocket count (assumes alternating turns)
        - Increments collision count on collision events
        - Tracks pin knockdowns (5-pin mode)
        - Detects shot start/end from track velocity data (if tracks provided)
        
        Args:
            events: List of Event objects (PocketEvent, CollisionEvent, or PinKnockdownEvent)
            tracks: Optional list of Track objects for shot detection
            
        Returns:
            Dictionary containing current match statistics
        """
        # Process track data for shot detection first (identifies the striker before scoring events)
        if tracks is not None:
            self._update_shot_detection(tracks)

        # Process each event
        for event in events:
            if isinstance(event, PocketEvent):
                self._process_pocket_event(event)
            elif isinstance(event, CollisionEvent):
                self._process_collision_event(event)
            elif isinstance(event, PinKnockdownEvent):
                self._process_pin_knockdown_event(event)
        
        # Return current statistics as dictionary
        return self._get_stats_dict()
    
    def update_tracks(self, tracks: List) -> None:
        """Update shot detection state from track data.
        
        This method can be called separately from update() when track data
        is available but no events need processing. It handles:
        - Detecting shot start (cue ball velocity > threshold after rest)
        - Detecting shot end (all balls at rest for 30 frames)
        - Computing average shot duration
        
        Args:
            tracks: List of Track objects from the current frame
        """
        self._update_shot_detection(tracks)
    
    def _update_shot_detection(self, tracks: List) -> None:
        """Internal method to detect shot start and end from track velocities.
        
        Shot detection logic:
        - Shot starts when cue ball velocity exceeds threshold after being at rest
        - Shot ends when all balls are at rest for rest_threshold (30) consecutive frames
        - Average shot duration is computed from all completed shots
        
        Args:
            tracks: List of Track objects from the current frame
        """
        if not tracks:
            return
        
        # Get active tracks inside the table area (when table_bounds is configured)
        active_tracks = [
            t for t in tracks
            if t.is_active and self._is_inside_table(getattr(t, "position", None))
        ]
        if not active_tracks:
            return
        
        # Compute velocity magnitudes for all active tracks
        # In 5-pin Magyarbiliárd, check if the white (Player 1) or yellow (Player 2) ball
        # is first struck by the cue stick.
        colored_cue_tracks = [
            t for t in active_tracks
            if getattr(t, "color_name", "") in ("white", "yellow")
            and self._compute_velocity_magnitude(t.velocity) > self.velocity_threshold
        ]
        if len(colored_cue_tracks) == 1:
            cue_ball = colored_cue_tracks[0]
        else:
            cue_ball = self._find_cue_ball(active_tracks)
        
        # Check if all balls are at rest
        all_at_rest = self._are_all_balls_at_rest(active_tracks)
        
        if not self.shot_in_progress:
            # Looking for shot start: cue ball velocity > threshold after rest
            if cue_ball is not None:
                cue_velocity = self._compute_velocity_magnitude(cue_ball.velocity)
                if cue_velocity > self.velocity_threshold:
                    # Shot started
                    self.shot_in_progress = True
                    self.carom_scored_in_current_shot = False
                    self.shot_start_time = time.time()
                    self.frames_at_rest = 0
                    self.stats.shots_taken += 1
                    cue_color = getattr(cue_ball, "color_name", "")
                    if cue_color == "white":
                        self.stats.current_player = 1
                    elif cue_color == "yellow":
                        self.stats.current_player = 2
                    logger.info(f"Shot {self.stats.shots_taken} started: "
                               f"player={self.stats.current_player}, "
                               f"cue_ball={cue_color or cue_ball.track_id}, "
                               f"velocity={cue_velocity:.2f}")
        else:
            # Shot in progress - looking for shot end (all balls at rest)
            if all_at_rest:
                self.frames_at_rest += 1
                
                if self.frames_at_rest >= self.rest_threshold:
                    # Shot ended - all balls at rest for 30 frames
                    shot_duration = time.time() - self.shot_start_time
                    self.shot_durations.append(shot_duration)
                    self.shot_in_progress = False
                    self.carom_scored_in_current_shot = False
                    self.frames_at_rest = 0
                    
                    # Compute average shot duration
                    self.stats.avg_shot_duration = (
                        sum(self.shot_durations) / len(self.shot_durations)
                    )
                    
                    logger.info(f"Shot ended: duration={shot_duration:.2f}s, "
                               f"avg_duration={self.stats.avg_shot_duration:.2f}s")
            else:
                # If balls were at rest between shots and a new cue ball (white/yellow) was just struck
                if self.frames_at_rest > 0 and len(colored_cue_tracks) == 1:
                    new_color = getattr(colored_cue_tracks[0], "color_name", "")
                    if new_color == "white":
                        self.stats.current_player = 1
                    elif new_color == "yellow":
                        self.stats.current_player = 2
                    self.carom_scored_in_current_shot = False
                # Balls still moving - reset rest counter
                self.frames_at_rest = 0
    
    def _find_cue_ball(self, tracks: List) -> Optional[object]:
        """Find the cue ball track from the list of active tracks.
        
        The cue ball is identified as track_id 0 (first tracked ball).
        If track_id 0 is not found, returns the track with the lowest ID.
        
        Args:
            tracks: List of active Track objects
            
        Returns:
            Track object for the cue ball, or None if no tracks
        """
        if not tracks:
            return None
        
        # Look for track_id 0 (cue ball)
        for track in tracks:
            if track.track_id == 0:
                return track
        
        # Fallback: return track with lowest ID
        return min(tracks, key=lambda t: t.track_id)
    
    def _are_all_balls_at_rest(self, tracks: List) -> bool:
        """Check if all active balls are at rest (velocity below threshold).
        
        Args:
            tracks: List of active Track objects
            
        Returns:
            True if all balls have velocity below threshold, False otherwise
        """
        for track in tracks:
            velocity_magnitude = self._compute_velocity_magnitude(track.velocity)
            if velocity_magnitude > self.velocity_threshold:
                return False
        return True
    
    def _is_inside_table(self, position: Optional[tuple]) -> bool:
        """Check whether a track position is inside the configured table bounds."""
        if self.table_bounds is None or position is None:
            return True
        x, y = position[0], position[1]
        return (
            self.table_bounds["x_min"] <= x <= self.table_bounds["x_max"]
            and self.table_bounds["y_min"] <= y <= self.table_bounds["y_max"]
        )

    @staticmethod
    def _compute_velocity_magnitude(velocity: tuple) -> float:
        """Compute the magnitude of a velocity vector.
        
        Args:
            velocity: Velocity tuple (vx, vy)
            
        Returns:
            Magnitude of the velocity vector
        """
        vx, vy = velocity[0], velocity[1]
        return math.sqrt(vx * vx + vy * vy)
    
    def _process_pocket_event(self, event: PocketEvent) -> None:
        """Process a pocket event and update statistics.
        
        Args:
            event: PocketEvent object
        """
        # Decrement ball count
        if self.stats.balls_on_table > 0:
            self.stats.balls_on_table -= 1
        
        # Track which ball was pocketed
        if event.track_id not in self.stats.pocketed_balls:
            self.stats.pocketed_balls.append(event.track_id)
        
        # Increment current player's pocket count
        self.stats.pockets_count[self.stats.current_player] += 1
        
        # Log event associated with current match
        self.event_log.append({
            "match_id": self.stats.match_id,
            "event_type": "pocket",
            "track_id": event.track_id,
            "pocket_location": event.pocket_location,
            "position": list(event.position),
            "timestamp": event.timestamp,
            "frame_id": event.frame_id,
            "player": self.stats.current_player
        })
        
        # Switch to next player (simple alternating turns for semester 1)
        # In a real game, this would depend on game rules (e.g., continue if legal pocket)
        self.stats.current_player = 2 if self.stats.current_player == 1 else 1
        
        logger.info(f"Pocket event processed: track_id={event.track_id}, "
                   f"pocket={event.pocket_location}, balls_remaining={self.stats.balls_on_table}")
    
    def _process_collision_event(self, event: CollisionEvent) -> None:
        """Process a collision event and update statistics.
        
        In Hungarian 120-point billiards (Magyarbiliárd - 120-as játék, 29. Pontozás),
        a red ball hit / carom (karambol) awards 4 points to the current player.
        
        Args:
            event: CollisionEvent object
        """
        # Increment total collision count
        self.stats.total_collisions += 1

        is_red_hit = bool(
            getattr(event, "is_red_ball_hit", False) or getattr(event, "points", 0) > 0
        )
        pts = int(getattr(event, "points", 0) or (RED_BALL_HIT_POINTS if is_red_hit else 0))

        log_entry = {
            "match_id": self.stats.match_id,
            "event_type": "collision",
            "track_id_1": event.track_id_1,
            "track_id_2": event.track_id_2,
            "position": list(event.position),
            "timestamp": event.timestamp,
            "frame_id": event.frame_id,
        }

        is_foul = bool(getattr(event, "is_foul", False))
        foul_reason = str(getattr(event, "foul_reason", ""))

        if is_foul:
            ev_player = getattr(event, "player", None)
            player = ev_player if ev_player in (1, 2) else self.stats.current_player
            self.stats.current_player = player
            self.stats.fouls[player] = self.stats.fouls.get(player, 0) + 1
            log_entry["is_foul"] = True
            log_entry["foul_reason"] = foul_reason
            log_entry["player"] = player
            logger.info(f"Foul (Szabálytalanság) recorded for player {player}: {foul_reason}")

        if is_red_hit and pts > 0 and not is_foul:
            if self.shot_in_progress and self.carom_scored_in_current_shot:
                # At most 1 carom (4 points) can be scored within a single shot
                is_red_hit = False
                pts = 0
            else:
                ev_player = getattr(event, "player", None)
                player = ev_player if ev_player in (1, 2) else self.stats.current_player
                self.stats.current_player = player
                if self.shot_in_progress:
                    self.carom_scored_in_current_shot = True
                self.stats.pockets_count[player] = self.stats.pockets_count.get(player, 0) + pts
                self.stats.carom_points[player] = self.stats.carom_points.get(player, 0) + pts
                self.stats.red_ball_hits[player] = self.stats.red_ball_hits.get(player, 0) + 1
                log_entry["is_red_ball_hit"] = True
                log_entry["points"] = pts
                log_entry["player"] = player
                if getattr(event, "cue_ball_color", ""):
                    log_entry["cue_ball_color"] = event.cue_ball_color
                logger.info(
                    f"Red ball hit (Karambol) processed: +{pts} pts for player {player}, "
                    f"total_score={self.stats.pockets_count[player]}"
                )
        if not (is_red_hit and pts > 0):
            logger.debug(
                f"Collision event processed: tracks {event.track_id_1} and {event.track_id_2}, "
                f"total_collisions={self.stats.total_collisions}"
            )

        self.event_log.append(log_entry)
    
    def _process_pin_knockdown_event(self, event: PinKnockdownEvent) -> None:
        """Process a pin knockdown event and update statistics.
        
        In Hungarian 5-pin billiards (Magyar bábus biliárd), pins are arranged
        in a single row with values 2-3-5-3-2 (outer 4 white, middle 1 red).
        Knocking down a pin awards its point value to the current player.
        
        Args:
            event: PinKnockdownEvent object
        """
        pin_value = int(
            getattr(event, "pin_value", 0)
            or PIN_VALUE_BY_NAME.get(event.pin_name, 2)
        )
        pin_color = (
            getattr(event, "pin_color", "")
            or PIN_COLOR_BY_NAME.get(event.pin_name, "white")
        )
        ev_player = getattr(event, "player", None)
        player = ev_player if ev_player in (1, 2) else self.stats.current_player
        self.stats.current_player = player

        # Award pin point value (2, 3, or 5) to current player
        self.stats.pockets_count[player] = self.stats.pockets_count.get(player, 0) + pin_value
        self.stats.pin_points[player] = self.stats.pin_points.get(player, 0) + pin_value
        self.stats.pins_knocked[player] = self.stats.pins_knocked.get(player, 0) + 1
        
        # Log event associated with current match
        self.event_log.append({
            "match_id": self.stats.match_id,
            "event_type": "pin_knockdown",
            "track_id": event.track_id,
            "pin_name": event.pin_name,
            "pin_value": pin_value,
            "pin_color": pin_color,
            "position": list(event.position),
            "timestamp": event.timestamp,
            "frame_id": event.frame_id,
            "player": player
        })
        
        logger.info(
            f"Pin knockdown processed: pin={event.pin_name} "
            f"(+{pin_value} pts, color={pin_color}), "
            f"ball_track={event.track_id}, player={player}, "
            f"total_score={self.stats.pockets_count[player]}"
        )
    
    def _get_stats_dict(self) -> Dict:
        """Get current statistics as a dictionary.
        
        Returns:
            Dictionary containing current match statistics
        """
        return {
            "match_id": self.stats.match_id,
            "balls_on_table": self.stats.balls_on_table,
            "pockets": self.stats.pockets_count.copy(),
            "pin_points": self.stats.pin_points.copy(),
            "pins_knocked": self.stats.pins_knocked.copy(),
            "carom_points": self.stats.carom_points.copy(),
            "red_ball_hits": self.stats.red_ball_hits.copy(),
            "fouls": self.stats.fouls.copy(),
            "shots_taken": self.stats.shots_taken,
            "avg_shot_duration": self.stats.avg_shot_duration,
            "total_collisions": self.stats.total_collisions,
            "current_player": self.stats.current_player
        }
    
    def set_match_metadata(self, match_id: str, game_type: str = "") -> None:
        """Set match metadata and associate all events/stats with the match.
        
        Configures the current match context. All subsequent events and statistics
        will be associated with this match_id. Resets the event log for the new match.
        
        Args:
            match_id: Unique match identifier (e.g., "match_20250329_001")
            game_type: Type of game being played (e.g., "8-ball", "9-ball")
        """
        self.stats.match_id = match_id
        self.game_type = game_type
        self.stats.start_time = time.time()
        
        # Reset event log for new match
        self.event_log = []
        
        logger.info(f"Match metadata set: match_id={match_id}, game_type={game_type}")
    
    def get_summary(self) -> Dict:
        """Generate match summary with total duration and final statistics.
        
        Produces a JSON-compatible dictionary containing all match metadata,
        final statistics, event log, and total duration. Also persists the
        summary to a JSON file in the configured output directory.
        
        Returns:
            Dictionary containing the complete match summary (JSON-serializable)
        """
        total_duration = time.time() - self.stats.start_time
        
        # Convert pockets_count keys to strings for JSON compatibility
        pockets_json = {str(k): v for k, v in self.stats.pockets_count.items()}
        pin_points_json = {str(k): v for k, v in self.stats.pin_points.items()}
        pins_knocked_json = {str(k): v for k, v in self.stats.pins_knocked.items()}
        carom_points_json = {str(k): v for k, v in self.stats.carom_points.items()}
        red_ball_hits_json = {str(k): v for k, v in self.stats.red_ball_hits.items()}
        fouls_json = {str(k): v for k, v in self.stats.fouls.items()}
        
        summary = {
            "match_id": self.stats.match_id,
            "game_type": self.game_type,
            "start_time": self.stats.start_time,
            "total_duration": round(total_duration, 2),
            "final_statistics": {
                "balls_on_table": self.stats.balls_on_table,
                "pockets": pockets_json,
                "pin_points": pin_points_json,
                "pins_knocked": pins_knocked_json,
                "carom_points": carom_points_json,
                "red_ball_hits": red_ball_hits_json,
                "fouls": fouls_json,
                "shots_taken": self.stats.shots_taken,
                "avg_shot_duration": round(self.stats.avg_shot_duration, 2),
                "total_collisions": self.stats.total_collisions,
                "pocketed_balls": self.stats.pocketed_balls.copy()
            },
            "events": self.event_log.copy()
        }
        
        logger.info(f"Match summary generated: duration={total_duration:.1f}s, "
                   f"shots={self.stats.shots_taken}, collisions={self.stats.total_collisions}")
        
        # Persist summary to JSON file
        self._persist_summary(summary)
        
        return summary
    
    def _persist_summary(self, summary: Dict) -> None:
        """Persist match summary to a JSON file.
        
        Saves the summary dictionary to a JSON file in the output directory.
        The filename format is: match_{match_id}.json
        If match_id is empty, uses 'match_unknown.json'.
        
        Args:
            summary: The match summary dictionary to persist
        """
        try:
            # Create output directory if it doesn't exist
            output_path = Path(self.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Generate filename from match_id
            match_id = summary.get("match_id", "") or "unknown"
            # Sanitize match_id for use as filename
            safe_match_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in match_id)
            filename = f"match_{safe_match_id}.json"
            
            filepath = output_path / filename
            
            # Write JSON file with pretty formatting
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Match summary persisted to: {filepath}")

            # Also persist match statistics and events to SQLite database
            self.persist_to_sqlite()
            
        except (OSError, IOError) as e:
            logger.error(f"Failed to persist match summary: {e}")
        except (TypeError, ValueError) as e:
            logger.error(f"Failed to serialize match summary to JSON: {e}")

    @property
    def db(self) -> StatsDatabase:
        """Lazy-initialized SQLite database instance for match statistics."""
        if self._db is None:
            self._db = StatsDatabase(output_dir=self.output_dir)
        return self._db

    def persist_to_sqlite(self) -> None:
        """Persist current match statistics and event log to the SQLite database."""
        try:
            self.db.upsert_match_stats(
                match_id=self.stats.match_id or "unknown",
                game_type=self.game_type or "5pin",
                start_time=self.stats.start_time,
                stats=self._get_stats_dict(),
            )
            for ev in self.event_log:
                self.db.insert_event(ev)
        except Exception as e:
            logger.debug(f"Could not persist stats to SQLite: {e}")
    
    @property
    def state(self) -> Dict:
        """Property for backward compatibility with existing code.
        
        Returns:
            Dictionary containing current match statistics
        """
        return self._get_stats_dict()
