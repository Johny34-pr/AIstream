"""SQLite database storage for billiard match statistics and events.

Implements the data persistence layer specified in the thesis plan
("Szakdolgozati tématerv" — Adatkezelés: SQLite adatbázis statisztikák tárolására).
"""

from contextlib import closing
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class StatsDatabase:
    """SQLite persistence layer for match statistics, player scores, and events."""

    DEFAULT_DB_FILENAME = "aistream_stats.db"

    def __init__(self, output_dir: str = "data/processed", db_filename: Optional[str] = None) -> None:
        self.output_dir = Path(output_dir)
        self.db_path = self.output_dir / (db_filename or self.DEFAULT_DB_FILENAME)
        self._initialized = False
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS matches (
                        match_id TEXT PRIMARY KEY,
                        game_type TEXT DEFAULT '5pin',
                        start_time REAL,
                        total_duration REAL DEFAULT 0.0,
                        p1_score INTEGER DEFAULT 0,
                        p2_score INTEGER DEFAULT 0,
                        p1_pin_points INTEGER DEFAULT 0,
                        p2_pin_points INTEGER DEFAULT 0,
                        p1_pins_knocked INTEGER DEFAULT 0,
                        p2_pins_knocked INTEGER DEFAULT 0,
                        p1_carom_points INTEGER DEFAULT 0,
                        p2_carom_points INTEGER DEFAULT 0,
                        p1_red_hits INTEGER DEFAULT 0,
                        p2_red_hits INTEGER DEFAULT 0,
                        p1_fouls INTEGER DEFAULT 0,
                        p2_fouls INTEGER DEFAULT 0,
                        shots_taken INTEGER DEFAULT 0,
                        avg_shot_duration REAL DEFAULT 0.0,
                        total_collisions INTEGER DEFAULT 0,
                        updated_at REAL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS match_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id TEXT,
                        frame_id INTEGER,
                        timestamp REAL,
                        event_type TEXT,
                        player INTEGER,
                        points INTEGER DEFAULT 0,
                        pin_name TEXT DEFAULT '',
                        pin_value INTEGER DEFAULT 0,
                        is_red_ball_hit INTEGER DEFAULT 0,
                        is_foul INTEGER DEFAULT 0,
                        foul_reason TEXT DEFAULT '',
                        position_x REAL DEFAULT 0.0,
                        position_y REAL DEFAULT 0.0,
                        created_at REAL
                    );
                    """
                )
                conn.commit()
            self._initialized = True
            logger.info(f"SQLite stats database initialized at: {self.db_path}")
        except Exception as e:
            logger.warning(f"Failed to initialize SQLite database at {self.db_path}: {e}")

    def upsert_match_stats(self, match_id: str, game_type: str, start_time: float, stats: Dict[str, Any]) -> None:
        """Insert or update current match statistics in SQLite."""
        if not self._initialized:
            self._ensure_schema()
        safe_id = match_id or "default_match"
        now = time.time()
        duration = max(0.0, now - start_time) if start_time > 0 else 0.0

        pockets = stats.get("pockets", {})
        pin_points = stats.get("pin_points", {})
        pins_knocked = stats.get("pins_knocked", {})
        carom_points = stats.get("carom_points", {})
        red_hits = stats.get("red_ball_hits", {})
        fouls = stats.get("fouls", {})

        def _get_p(d: Dict, p: int) -> int:
            return int(d.get(p, d.get(str(p), 0)))

        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO matches (
                        match_id, game_type, start_time, total_duration,
                        p1_score, p2_score, p1_pin_points, p2_pin_points,
                        p1_pins_knocked, p2_pins_knocked, p1_carom_points, p2_carom_points,
                        p1_red_hits, p2_red_hits, p1_fouls, p2_fouls,
                        shots_taken, avg_shot_duration, total_collisions, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id) DO UPDATE SET
                        game_type = excluded.game_type,
                        total_duration = excluded.total_duration,
                        p1_score = excluded.p1_score,
                        p2_score = excluded.p2_score,
                        p1_pin_points = excluded.p1_pin_points,
                        p2_pin_points = excluded.p2_pin_points,
                        p1_pins_knocked = excluded.p1_pins_knocked,
                        p2_pins_knocked = excluded.p2_pins_knocked,
                        p1_carom_points = excluded.p1_carom_points,
                        p2_carom_points = excluded.p2_carom_points,
                        p1_red_hits = excluded.p1_red_hits,
                        p2_red_hits = excluded.p2_red_hits,
                        p1_fouls = excluded.p1_fouls,
                        p2_fouls = excluded.p2_fouls,
                        shots_taken = excluded.shots_taken,
                        avg_shot_duration = excluded.avg_shot_duration,
                        total_collisions = excluded.total_collisions,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        safe_id,
                        game_type or "5pin",
                        float(start_time),
                        round(duration, 2),
                        _get_p(pockets, 1),
                        _get_p(pockets, 2),
                        _get_p(pin_points, 1),
                        _get_p(pin_points, 2),
                        _get_p(pins_knocked, 1),
                        _get_p(pins_knocked, 2),
                        _get_p(carom_points, 1),
                        _get_p(carom_points, 2),
                        _get_p(red_hits, 1),
                        _get_p(red_hits, 2),
                        _get_p(fouls, 1),
                        _get_p(fouls, 2),
                        int(stats.get("shots_taken", 0)),
                        float(stats.get("avg_shot_duration", 0.0)),
                        int(stats.get("total_collisions", 0)),
                        now,
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.debug(f"SQLite upsert_match_stats error: {e}")

    def insert_event(self, event_entry: Dict[str, Any]) -> None:
        """Record a match event in the `match_events` SQLite table."""
        if not self._initialized:
            self._ensure_schema()
        pos = event_entry.get("position", [0.0, 0.0])
        px = float(pos[0]) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 0.0
        py = float(pos[1]) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 0.0

        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO match_events (
                        match_id, frame_id, timestamp, event_type, player,
                        points, pin_name, pin_value, is_red_ball_hit,
                        is_foul, foul_reason, position_x, position_y, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(event_entry.get("match_id") or "default_match"),
                        int(event_entry.get("frame_id", 0)),
                        float(event_entry.get("timestamp", 0.0)),
                        str(event_entry.get("event_type", "")),
                        int(event_entry.get("player") or 0),
                        int(event_entry.get("points", 0) or event_entry.get("pin_value", 0) or 0),
                        str(event_entry.get("pin_name", "")),
                        int(event_entry.get("pin_value", 0)),
                        1 if event_entry.get("is_red_ball_hit") else 0,
                        1 if event_entry.get("is_foul") else 0,
                        str(event_entry.get("foul_reason", "")),
                        px,
                        py,
                        time.time(),
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.debug(f"SQLite insert_event error: {e}")

    def get_recent_matches(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Return the most recently updated matches from SQLite."""
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM matches ORDER BY updated_at DESC LIMIT ?;",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.debug(f"SQLite get_recent_matches error: {e}")
            return []

    def get_match_events(self, match_id: str) -> List[Dict[str, Any]]:
        """Return all recorded events for a given `match_id`."""
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM match_events WHERE match_id = ? ORDER BY frame_id ASC, id ASC;",
                    (str(match_id or "default_match"),),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.debug(f"SQLite get_match_events error: {e}")
            return []
