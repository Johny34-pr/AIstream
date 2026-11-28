"""Unit tests for StatsEngine match metadata and summary functionality.

Tests cover:
- set_match_metadata() accepts match_id and game_type
- Events and stats are associated with current match_id
- get_summary() generates complete match summary
- Summary includes total duration and final statistics
- Summary output is JSON-compatible (serializable)
- JSON file persistence
"""

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from cv.src.pipeline.stats import StatsEngine, MatchStats
from cv.src.pipeline.events import PocketEvent, CollisionEvent


class TestSetMatchMetadata:
    """Tests for set_match_metadata() method."""

    def test_accepts_match_id_and_game_type(self):
        """set_match_metadata should accept match_id and game_type parameters."""
        engine = StatsEngine()
        engine.set_match_metadata("match_20250329_001", "8-ball")
        
        assert engine.stats.match_id == "match_20250329_001"
        assert engine.game_type == "8-ball"

    def test_sets_start_time(self):
        """set_match_metadata should set the start_time to current time."""
        engine = StatsEngine()
        before = time.time()
        engine.set_match_metadata("test_match", "9-ball")
        after = time.time()
        
        assert before <= engine.stats.start_time <= after

    def test_game_type_defaults_to_empty(self):
        """game_type should default to empty string if not provided."""
        engine = StatsEngine()
        engine.set_match_metadata("test_match")
        
        assert engine.game_type == ""

    def test_resets_event_log(self):
        """set_match_metadata should reset the event log for a new match."""
        engine = StatsEngine()
        engine.set_match_metadata("match_1", "8-ball")
        
        # Process some events
        event = PocketEvent(track_id=1, pocket_location="corner_tl",
                           position=(100.0, 50.0), timestamp=1.0, frame_id=10)
        engine.update([event])
        assert len(engine.event_log) == 1
        
        # Set new match metadata - should reset event log
        engine.set_match_metadata("match_2", "9-ball")
        assert len(engine.event_log) == 0


class TestEventMatchAssociation:
    """Tests that events and stats are associated with current match_id."""

    def test_pocket_event_logged_with_match_id(self):
        """Pocket events should be logged with the current match_id."""
        engine = StatsEngine()
        engine.set_match_metadata("match_abc", "8-ball")
        
        event = PocketEvent(track_id=5, pocket_location="corner_tr",
                           position=(1180.0, 50.0), timestamp=2.5, frame_id=75)
        engine.update([event])
        
        assert len(engine.event_log) == 1
        assert engine.event_log[0]["match_id"] == "match_abc"
        assert engine.event_log[0]["event_type"] == "pocket"
        assert engine.event_log[0]["track_id"] == 5

    def test_collision_event_logged_with_match_id(self):
        """Collision events should be logged with the current match_id."""
        engine = StatsEngine()
        engine.set_match_metadata("match_xyz", "9-ball")
        
        event = CollisionEvent(track_id_1=1, track_id_2=3,
                              position=(500.0, 300.0), timestamp=3.0, frame_id=90)
        engine.update([event])
        
        assert len(engine.event_log) == 1
        assert engine.event_log[0]["match_id"] == "match_xyz"
        assert engine.event_log[0]["event_type"] == "collision"
        assert engine.event_log[0]["track_id_1"] == 1
        assert engine.event_log[0]["track_id_2"] == 3

    def test_stats_dict_includes_match_id(self):
        """The stats dictionary should include the current match_id."""
        engine = StatsEngine()
        engine.set_match_metadata("match_test", "8-ball")
        
        stats = engine.update([])
        assert stats["match_id"] == "match_test"


class TestGetSummary:
    """Tests for get_summary() method."""

    def test_returns_dict_with_required_fields(self):
        """get_summary should return a dict with all required fields."""
        engine = StatsEngine()
        engine.set_match_metadata("match_001", "8-ball")
        
        summary = engine.get_summary()
        
        assert "match_id" in summary
        assert "game_type" in summary
        assert "start_time" in summary
        assert "total_duration" in summary
        assert "final_statistics" in summary
        assert "events" in summary

    def test_includes_total_duration(self):
        """get_summary should include total_duration as a positive number."""
        engine = StatsEngine()
        engine.set_match_metadata("match_001", "8-ball")
        
        # Small delay to ensure duration > 0
        time.sleep(0.01)
        
        summary = engine.get_summary()
        assert summary["total_duration"] >= 0

    def test_includes_final_statistics(self):
        """get_summary should include final statistics with all stat fields."""
        engine = StatsEngine()
        engine.set_match_metadata("match_001", "8-ball")
        
        # Process some events
        pocket = PocketEvent(track_id=1, pocket_location="corner_tl",
                            position=(100.0, 50.0), timestamp=1.0, frame_id=10)
        collision = CollisionEvent(track_id_1=2, track_id_2=3,
                                  position=(500.0, 300.0), timestamp=2.0, frame_id=60)
        engine.update([pocket, collision])
        
        summary = engine.get_summary()
        final_stats = summary["final_statistics"]
        
        assert final_stats["balls_on_table"] == 15
        assert final_stats["shots_taken"] == 0
        assert final_stats["total_collisions"] == 1
        assert final_stats["pocketed_balls"] == [1]
        assert "pockets" in final_stats
        assert "avg_shot_duration" in final_stats

    def test_includes_event_log(self):
        """get_summary should include the event log."""
        engine = StatsEngine()
        engine.set_match_metadata("match_001", "8-ball")
        
        event = PocketEvent(track_id=7, pocket_location="side_t",
                           position=(640.0, 50.0), timestamp=5.0, frame_id=150)
        engine.update([event])
        
        summary = engine.get_summary()
        assert len(summary["events"]) == 1
        assert summary["events"][0]["track_id"] == 7

    def test_output_is_json_serializable(self):
        """get_summary output should be fully JSON-serializable."""
        engine = StatsEngine(output_dir=tempfile.mkdtemp())
        engine.set_match_metadata("match_json_test", "8-ball")
        
        # Process various events
        pocket = PocketEvent(track_id=1, pocket_location="corner_tl",
                            position=(100.0, 50.0), timestamp=1.0, frame_id=10)
        collision = CollisionEvent(track_id_1=2, track_id_2=3,
                                  position=(500.0, 300.0), timestamp=2.0, frame_id=60)
        engine.update([pocket, collision])
        
        summary = engine.get_summary()
        
        # This should not raise any exception
        json_str = json.dumps(summary)
        assert isinstance(json_str, str)
        
        # Verify round-trip
        parsed = json.loads(json_str)
        assert parsed["match_id"] == "match_json_test"
        assert parsed["game_type"] == "8-ball"


class TestJsonPersistence:
    """Tests for JSON file persistence."""

    def test_persists_summary_to_json_file(self):
        """get_summary should persist the summary to a JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = StatsEngine(output_dir=tmpdir)
            engine.set_match_metadata("match_persist_test", "8-ball")
            
            engine.get_summary()
            
            # Check file was created
            expected_file = Path(tmpdir) / "match_match_persist_test.json"
            assert expected_file.exists()

    def test_persisted_file_contains_valid_json(self):
        """The persisted JSON file should contain valid, parseable JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = StatsEngine(output_dir=tmpdir)
            engine.set_match_metadata("match_valid_json", "9-ball")
            
            pocket = PocketEvent(track_id=2, pocket_location="corner_br",
                                position=(1180.0, 670.0), timestamp=3.0, frame_id=90)
            engine.update([pocket])
            engine.get_summary()
            
            filepath = Path(tmpdir) / "match_match_valid_json.json"
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            assert data["match_id"] == "match_valid_json"
            assert data["game_type"] == "9-ball"
            assert data["final_statistics"]["balls_on_table"] == 15
            assert data["final_statistics"]["total_collisions"] == 0
            assert len(data["events"]) == 1

    def test_creates_output_directory_if_missing(self):
        """Should create the output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_dir = os.path.join(tmpdir, "nested", "output")
            engine = StatsEngine(output_dir=nested_dir)
            engine.set_match_metadata("match_nested", "8-ball")
            
            engine.get_summary()
            
            assert Path(nested_dir).exists()
            expected_file = Path(nested_dir) / "match_match_nested.json"
            assert expected_file.exists()

    def test_sanitizes_match_id_for_filename(self):
        """Should sanitize match_id to create a safe filename."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = StatsEngine(output_dir=tmpdir)
            engine.set_match_metadata("match/with:special chars!", "8-ball")
            
            engine.get_summary()
            
            # File should exist with sanitized name
            files = list(Path(tmpdir).glob("match_*.json"))
            assert len(files) == 1
            # Filename should not contain special characters
            assert "/" not in files[0].name
            assert ":" not in files[0].name

    def test_handles_empty_match_id(self):
        """Should handle empty match_id gracefully using 'unknown'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = StatsEngine(output_dir=tmpdir)
            # Don't set match metadata (match_id stays empty)
            
            engine.get_summary()
            
            expected_file = Path(tmpdir) / "match_unknown.json"
            assert expected_file.exists()

    def test_default_output_dir(self):
        """Should default to 'data/processed' when no output_dir specified."""
        engine = StatsEngine()
        assert engine.output_dir == "data/processed"

    def test_custom_output_dir(self):
        """Should use the provided output_dir."""
        engine = StatsEngine(output_dir="/tmp/custom_output")
        assert engine.output_dir == "/tmp/custom_output"


# --- Event processing and shot detection ---

from dataclasses import dataclass
from typing import Tuple
from unittest.mock import patch


@dataclass
class MockTrack:
    """Mock Track object for testing shot detection."""
    track_id: int
    position: Tuple[float, float] = (100.0, 100.0)
    velocity: Tuple[float, float] = (0.0, 0.0)
    is_active: bool = True


class TestStatsEngineEventProcessing:
    """Tests for basic event processing in StatsEngine."""

    def test_initial_state(self):
        """Verify initial state has 16 balls and zero counts."""
        engine = StatsEngine()
        stats = engine._get_stats_dict()
        
        assert stats["balls_on_table"] == 16
        assert stats["pockets"] == {1: 0, 2: 0}
        assert stats["shots_taken"] == 0
        assert stats["avg_shot_duration"] == 0.0
        assert stats["total_collisions"] == 0
        assert stats["current_player"] == 1

    def test_pocket_event_decrements_ball_count(self):
        """Verify ball count decreases on pocket event."""
        engine = StatsEngine()
        event = PocketEvent(
            track_id=5,
            pocket_location="corner_tl",
            position=(100.0, 50.0),
            timestamp=1.0,
            frame_id=30
        )
        
        stats = engine.update([event])
        assert stats["balls_on_table"] == 15

    def test_multiple_pocket_events(self):
        """Verify ball count decreases correctly with multiple pockets."""
        engine = StatsEngine()
        events = [
            PocketEvent(track_id=1, pocket_location="corner_tl", position=(100, 50), timestamp=1.0, frame_id=30),
            PocketEvent(track_id=2, pocket_location="corner_tr", position=(1180, 50), timestamp=2.0, frame_id=60),
            PocketEvent(track_id=3, pocket_location="side_t", position=(640, 50), timestamp=3.0, frame_id=90),
        ]
        
        stats = engine.update(events)
        assert stats["balls_on_table"] == 13

    def test_pocket_event_increments_player_count(self):
        """Verify pocket count increments for current player."""
        engine = StatsEngine()
        event = PocketEvent(
            track_id=5,
            pocket_location="corner_tl",
            position=(100.0, 50.0),
            timestamp=1.0,
            frame_id=30
        )
        
        stats = engine.update([event])
        # Player 1 was current, so player 1 gets the pocket
        assert stats["pockets"][1] == 1
        assert stats["pockets"][2] == 0

    def test_alternating_turns(self):
        """Verify player alternates after each pocket event."""
        engine = StatsEngine()
        
        # First pocket - player 1
        event1 = PocketEvent(track_id=1, pocket_location="corner_tl", position=(100, 50), timestamp=1.0, frame_id=30)
        stats = engine.update([event1])
        assert stats["pockets"][1] == 1
        assert stats["current_player"] == 2  # Switched to player 2
        
        # Second pocket - player 2
        event2 = PocketEvent(track_id=2, pocket_location="corner_tr", position=(1180, 50), timestamp=2.0, frame_id=60)
        stats = engine.update([event2])
        assert stats["pockets"][2] == 1
        assert stats["current_player"] == 1  # Switched back to player 1

    def test_collision_event_increments_count(self):
        """Verify collision count increments on collision event."""
        engine = StatsEngine()
        event = CollisionEvent(
            track_id_1=1,
            track_id_2=2,
            position=(200.0, 300.0),
            timestamp=1.5,
            frame_id=45
        )
        
        stats = engine.update([event])
        assert stats["total_collisions"] == 1

    def test_multiple_collision_events(self):
        """Verify collision count increments correctly with multiple collisions."""
        engine = StatsEngine()
        events = [
            CollisionEvent(track_id_1=1, track_id_2=2, position=(200, 300), timestamp=1.0, frame_id=30),
            CollisionEvent(track_id_1=3, track_id_2=4, position=(400, 500), timestamp=1.5, frame_id=45),
            CollisionEvent(track_id_1=1, track_id_2=5, position=(300, 200), timestamp=2.0, frame_id=60),
        ]
        
        stats = engine.update(events)
        assert stats["total_collisions"] == 3

    def test_mixed_events(self):
        """Verify correct processing of mixed pocket and collision events."""
        engine = StatsEngine()
        events = [
            CollisionEvent(track_id_1=0, track_id_2=5, position=(200, 300), timestamp=1.0, frame_id=30),
            PocketEvent(track_id=5, pocket_location="corner_tl", position=(100, 50), timestamp=1.5, frame_id=45),
            CollisionEvent(track_id_1=0, track_id_2=3, position=(400, 400), timestamp=2.0, frame_id=60),
        ]
        
        stats = engine.update(events)
        assert stats["balls_on_table"] == 15
        assert stats["total_collisions"] == 2
        assert stats["pockets"][1] == 1

    def test_ball_count_does_not_go_below_zero(self):
        """Verify ball count doesn't go negative."""
        engine = StatsEngine()
        engine.stats.balls_on_table = 1
        
        event = PocketEvent(track_id=15, pocket_location="corner_tl", position=(100, 50), timestamp=1.0, frame_id=30)
        stats = engine.update([event])
        assert stats["balls_on_table"] == 0
        
        # Another pocket event shouldn't go below 0
        event2 = PocketEvent(track_id=14, pocket_location="corner_tr", position=(1180, 50), timestamp=2.0, frame_id=60)
        stats = engine.update([event2])
        assert stats["balls_on_table"] == 0

    def test_update_with_empty_events(self):
        """Verify update with empty event list returns current stats unchanged."""
        engine = StatsEngine()
        stats = engine.update([])
        assert stats["balls_on_table"] == 16
        assert stats["total_collisions"] == 0


class TestStatsEngineShotDetection:
    """Tests for shot detection logic in StatsEngine."""

    def test_shot_start_detected_when_cue_ball_moves(self):
        """Verify shot is detected when cue ball velocity exceeds threshold."""
        engine = StatsEngine()
        
        # Cue ball at rest
        tracks_rest = [MockTrack(track_id=0, velocity=(0.0, 0.0))]
        engine.update([], tracks=tracks_rest)
        assert engine.stats.shots_taken == 0
        assert engine.shot_in_progress is False
        
        # Cue ball starts moving (velocity > threshold of 2.0)
        tracks_moving = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
        engine.update([], tracks=tracks_moving)
        assert engine.stats.shots_taken == 1
        assert engine.shot_in_progress is True

    def test_shot_not_started_below_threshold(self):
        """Verify shot is not detected when cue ball velocity is below threshold."""
        engine = StatsEngine()
        
        # Cue ball moving slowly (below threshold of 2.0)
        tracks = [MockTrack(track_id=0, velocity=(1.0, 0.5))]
        engine.update([], tracks=tracks)
        assert engine.stats.shots_taken == 0
        assert engine.shot_in_progress is False

    def test_shot_end_detected_when_all_at_rest(self):
        """Verify shot ends when all balls are at rest for 30 frames."""
        engine = StatsEngine()
        
        # Start a shot
        tracks_moving = [
            MockTrack(track_id=0, velocity=(5.0, 3.0)),
            MockTrack(track_id=1, velocity=(0.0, 0.0)),
        ]
        engine.update([], tracks=tracks_moving)
        assert engine.shot_in_progress is True
        
        # Simulate all balls at rest for 30 frames
        tracks_rest = [
            MockTrack(track_id=0, velocity=(0.0, 0.0)),
            MockTrack(track_id=1, velocity=(0.0, 0.0)),
        ]
        for _ in range(30):
            engine.update([], tracks=tracks_rest)
        
        assert engine.shot_in_progress is False
        assert len(engine.shot_durations) == 1

    def test_shot_not_ended_before_30_frames(self):
        """Verify shot doesn't end before 30 consecutive rest frames."""
        engine = StatsEngine()
        
        # Start a shot
        tracks_moving = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
        engine.update([], tracks=tracks_moving)
        assert engine.shot_in_progress is True
        
        # Only 29 frames at rest - shot should still be in progress
        tracks_rest = [MockTrack(track_id=0, velocity=(0.0, 0.0))]
        for _ in range(29):
            engine.update([], tracks=tracks_rest)
        
        assert engine.shot_in_progress is True

    def test_rest_counter_resets_on_movement(self):
        """Verify rest counter resets when a ball moves during rest period."""
        engine = StatsEngine()
        
        # Start a shot
        tracks_moving = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
        engine.update([], tracks=tracks_moving)
        
        # 20 frames at rest
        tracks_rest = [MockTrack(track_id=0, velocity=(0.0, 0.0))]
        for _ in range(20):
            engine.update([], tracks=tracks_rest)
        
        # Ball moves again - resets counter
        tracks_moving_again = [MockTrack(track_id=0, velocity=(3.0, 2.0))]
        engine.update([], tracks=tracks_moving_again)
        assert engine.frames_at_rest == 0
        assert engine.shot_in_progress is True
        
        # Need another 30 frames at rest to end shot
        for _ in range(30):
            engine.update([], tracks=tracks_rest)
        
        assert engine.shot_in_progress is False

    def test_average_shot_duration_computed(self):
        """Verify average shot duration is computed from completed shots."""
        engine = StatsEngine()
        
        # Use a fixed time for predictable results
        with patch('cv.src.pipeline.stats.time.time') as mock_time:
            # Shot 1: starts at t=0, ends at t=5
            mock_time.return_value = 0.0
            tracks_moving = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
            engine.update([], tracks=tracks_moving)
            
            mock_time.return_value = 5.0
            tracks_rest = [MockTrack(track_id=0, velocity=(0.0, 0.0))]
            for _ in range(30):
                engine.update([], tracks=tracks_rest)
            
            assert engine.stats.avg_shot_duration == 5.0
            
            # Shot 2: starts at t=10, ends at t=13
            mock_time.return_value = 10.0
            engine.update([], tracks=tracks_moving)
            
            mock_time.return_value = 13.0
            for _ in range(30):
                engine.update([], tracks=tracks_rest)
            
            # Average of 5.0 and 3.0 = 4.0
            assert engine.stats.avg_shot_duration == 4.0

    def test_find_cue_ball_by_track_id_zero(self):
        """Verify cue ball is found by track_id 0."""
        engine = StatsEngine()
        tracks = [
            MockTrack(track_id=3, velocity=(0.0, 0.0)),
            MockTrack(track_id=0, velocity=(5.0, 0.0)),
            MockTrack(track_id=1, velocity=(0.0, 0.0)),
        ]
        
        cue_ball = engine._find_cue_ball(tracks)
        assert cue_ball is not None
        assert cue_ball.track_id == 0

    def test_find_cue_ball_fallback_to_lowest_id(self):
        """Verify fallback to lowest track_id when track_id 0 is not present."""
        engine = StatsEngine()
        tracks = [
            MockTrack(track_id=3, velocity=(0.0, 0.0)),
            MockTrack(track_id=2, velocity=(5.0, 0.0)),
            MockTrack(track_id=5, velocity=(0.0, 0.0)),
        ]
        
        cue_ball = engine._find_cue_ball(tracks)
        assert cue_ball is not None
        assert cue_ball.track_id == 2

    def test_find_cue_ball_empty_tracks(self):
        """Verify None returned for empty track list."""
        engine = StatsEngine()
        cue_ball = engine._find_cue_ball([])
        assert cue_ball is None

    def test_all_balls_at_rest(self):
        """Verify all balls at rest detection."""
        engine = StatsEngine()
        tracks = [
            MockTrack(track_id=0, velocity=(0.0, 0.0)),
            MockTrack(track_id=1, velocity=(0.5, 0.5)),  # magnitude ~0.7, below threshold 2.0
            MockTrack(track_id=2, velocity=(0.0, 0.0)),
        ]
        
        assert engine._are_all_balls_at_rest(tracks) is True

    def test_not_all_balls_at_rest(self):
        """Verify detection when some balls are still moving."""
        engine = StatsEngine()
        tracks = [
            MockTrack(track_id=0, velocity=(0.0, 0.0)),
            MockTrack(track_id=1, velocity=(3.0, 4.0)),  # magnitude 5.0, above threshold
            MockTrack(track_id=2, velocity=(0.0, 0.0)),
        ]
        
        assert engine._are_all_balls_at_rest(tracks) is False

    def test_velocity_magnitude_computation(self):
        """Verify velocity magnitude computation."""
        assert StatsEngine._compute_velocity_magnitude((3.0, 4.0)) == 5.0
        assert StatsEngine._compute_velocity_magnitude((0.0, 0.0)) == 0.0
        assert abs(StatsEngine._compute_velocity_magnitude((1.0, 1.0)) - 1.4142135623730951) < 1e-10

    def test_update_tracks_standalone(self):
        """Verify update_tracks can be called independently."""
        engine = StatsEngine()
        
        # Should not raise and should detect shot start
        tracks = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
        engine.update_tracks(tracks)
        assert engine.shot_in_progress is True
        assert engine.stats.shots_taken == 1

    def test_shot_detection_with_inactive_tracks(self):
        """Verify inactive tracks are ignored in shot detection."""
        engine = StatsEngine()
        
        # Only inactive tracks - should not detect shot
        tracks = [
            MockTrack(track_id=0, velocity=(10.0, 10.0), is_active=False),
        ]
        engine.update([], tracks=tracks)
        assert engine.shot_in_progress is False
        assert engine.stats.shots_taken == 0

    def test_shot_detection_with_empty_tracks(self):
        """Verify empty track list doesn't cause errors."""
        engine = StatsEngine()
        engine.update([], tracks=[])
        assert engine.shot_in_progress is False

    def test_multiple_shots_counted(self):
        """Verify multiple shots are counted correctly."""
        engine = StatsEngine()
        
        tracks_moving = [MockTrack(track_id=0, velocity=(5.0, 3.0))]
        tracks_rest = [MockTrack(track_id=0, velocity=(0.0, 0.0))]
        
        # Shot 1
        engine.update([], tracks=tracks_moving)
        for _ in range(30):
            engine.update([], tracks=tracks_rest)
        
        # Shot 2
        engine.update([], tracks=tracks_moving)
        for _ in range(30):
            engine.update([], tracks=tracks_rest)
        
        assert engine.stats.shots_taken == 2
        assert len(engine.shot_durations) == 2


class TestStatsEngineOutput:
    """Tests for statistics dictionary output."""

    def test_stats_dict_structure(self):
        """Verify the output dictionary has all required keys."""
        engine = StatsEngine()
        stats = engine.update([])
        
        required_keys = ["match_id", "balls_on_table", "pockets", "shots_taken",
                        "avg_shot_duration", "total_collisions", "current_player"]
        for key in required_keys:
            assert key in stats, f"Missing key: {key}"

    def test_stats_dict_returns_copy_of_pockets(self):
        """Verify pockets dict is a copy (not a reference)."""
        engine = StatsEngine()
        stats = engine.update([])
        
        # Modifying the returned dict should not affect internal state
        stats["pockets"][1] = 999
        internal_stats = engine._get_stats_dict()
        assert internal_stats["pockets"][1] == 0

    def test_sqlite_database_and_foul_tracking(self):
        """Verify SQLite database persistence and foul (szabálytalanság) tracking."""
        import tempfile
        from cv.src.pipeline.events import CollisionEvent, PinKnockdownEvent

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = StatsEngine(output_dir=tmpdir)
            engine.set_match_metadata("hun_sqlite_test", "5pin")

            # Score a 5-point middle red pin for Player 1 and record a foul for Player 2
            pin_ev = PinKnockdownEvent(pin_name="pin_3", pin_value=5, pin_color="red", player=1, frame_id=10)
            foul_ev = CollisionEvent(
                track_id_1=1,
                track_id_2=2,
                ball_1_color="yellow",
                ball_2_color="red",
                is_red_ball_hit=False,
                points=0,
                player=2,
                is_foul=True,
                foul_reason="Szabálytalan lökés",
                frame_id=25,
            )
            stats = engine.update([pin_ev, foul_ev])
            assert stats["pockets"][1] == 5
            assert stats["fouls"][2] == 1

            engine.get_summary()
            matches = engine.db.get_recent_matches()
            assert len(matches) == 1
            assert matches[0]["match_id"] == "hun_sqlite_test"
            assert matches[0]["p1_score"] == 5
            assert matches[0]["p2_fouls"] == 1
            events_db = engine.db.get_match_events("hun_sqlite_test")
            assert len(events_db) == 2
