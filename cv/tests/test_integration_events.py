"""Integration tests for event detection accuracy.

Tests the EventDetector with synthetic track data to verify:
- Pocket events are generated at correct frame/position when tracks exit table boundary
- Collision events are generated when balls are within threshold distance
- False positive suppression works (temporary exits don't generate events)
- Collision duplicate suppression works (same collision not reported multiple times)

Validates: Requirements 7.1, 8.1, 17.4
"""

import pytest

from cv.src.pipeline.events import CollisionEvent, EventDetector, PocketEvent
from cv.src.pipeline.track import Track


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_track(
    track_id: int,
    position: tuple,
    velocity: tuple = (0.0, 0.0),
    is_active: bool = True,
    bbox: tuple = None,
    trajectory: list = None,
) -> Track:
    """Create a Track object with sensible defaults for testing.

    Uses the real Track dataclass from the pipeline so that the EventDetector
    receives the same object type it would in production.
    """
    if bbox is None:
        # Derive a 30x30 bbox centered on position
        x, y = position
        bbox = (int(x) - 15, int(y) - 15, 30, 30)
    if trajectory is None:
        trajectory = [position]

    return Track(
        track_id=track_id,
        bbox=bbox,
        position=position,
        velocity=velocity,
        trajectory=trajectory,
        confidence=0.95,
        frames_since_update=0,
        is_active=is_active,
        kalman_filter=None,  # Not needed for event detection
    )


# ---------------------------------------------------------------------------
# Table configuration used across tests
# ---------------------------------------------------------------------------

TABLE_CONFIG = {
    "bounds": {
        "x_min": 100,
        "x_max": 1100,
        "y_min": 50,
        "y_max": 600,
    },
    "pockets": [
        {"name": "corner_tl", "position": [100, 50], "radius": 40},
        {"name": "corner_tr", "position": [1100, 50], "radius": 40},
        {"name": "side_t", "position": [600, 50], "radius": 40},
        {"name": "corner_bl", "position": [100, 600], "radius": 40},
        {"name": "corner_br", "position": [1100, 600], "radius": 40},
        {"name": "side_b", "position": [600, 600], "radius": 40},
    ],
    "collision_threshold": 35.0,
}


# ---------------------------------------------------------------------------
# Integration Test: Pocket Event Detection Accuracy
# ---------------------------------------------------------------------------

class TestPocketEventAccuracy:
    """Integration tests verifying pocket events are detected at correct timestamps."""

    def test_pocket_event_at_correct_frame_and_position(self):
        """Simulate a track exiting the table boundary toward corner_tl.

        Ground truth: pocket event should fire at frame 4 (0-indexed) after
        5 consecutive frames outside the boundary (min_exit_frames=5).
        """
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Track moves outside the table toward corner_tl
        track = make_track(
            track_id=1,
            position=(90.0, 45.0),  # Outside x_min=100, y_min=50
            velocity=(5.0, 2.0),    # Moving toward pocket at (100, 50)
        )

        all_events = []
        for frame in range(10):
            events = detector.update([track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Exactly one pocket event should be generated
        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 1

        event = pocket_events[0]
        # Event fires at frame 4 (after 5 consecutive outside frames: 0,1,2,3,4)
        assert event.frame_id == 4
        assert event.track_id == 1
        assert event.pocket_location == "corner_tl"
        assert event.position == (90.0, 45.0)

    def test_pocket_event_at_corner_br(self):
        """Simulate a track exiting toward the bottom-right corner pocket."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Track outside bottom-right corner, moving toward pocket at (1100, 600)
        track = make_track(
            track_id=7,
            position=(1110.0, 610.0),
            velocity=(-3.0, -2.0),  # Moving toward pocket (1100, 600)
        )

        all_events = []
        for frame in range(10):
            events = detector.update([track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 1

        event = pocket_events[0]
        assert event.frame_id == 4
        assert event.track_id == 7
        assert event.pocket_location == "corner_br"

    def test_multiple_balls_pocketed_independently(self):
        """Two balls exit at different pockets in the same sequence of frames."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Ball 1 exits at corner_tl
        track1 = make_track(
            track_id=1,
            position=(90.0, 45.0),
            velocity=(5.0, 2.0),  # Toward (100, 50)
        )
        # Ball 2 exits at side_b
        track2 = make_track(
            track_id=2,
            position=(600.0, 610.0),
            velocity=(0.0, -3.0),  # Toward (600, 600)
        )

        all_events = []
        for frame in range(10):
            events = detector.update([track1, track2], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 2

        pocketed_ids = {e.track_id for e in pocket_events}
        assert pocketed_ids == {1, 2}

        pocketed_locations = {e.pocket_location for e in pocket_events}
        assert "corner_tl" in pocketed_locations
        assert "side_b" in pocketed_locations

    def test_track_marked_inactive_after_pocket(self):
        """After a pocket event, the track should be marked inactive."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        track = make_track(
            track_id=3,
            position=(90.0, 45.0),
            velocity=(5.0, 2.0),
        )

        for frame in range(10):
            detector.update([track], frame_id=frame, timestamp=frame / 30.0)

        # Track should be inactive after pocket event
        assert track.is_active is False


# ---------------------------------------------------------------------------
# Integration Test: False Positive Suppression
# ---------------------------------------------------------------------------

class TestFalsePositiveSuppression:
    """Verify that temporary exits (bouncing off rail) don't generate pocket events."""

    def test_temporary_exit_no_event(self):
        """Track exits for 3 frames then returns — no pocket event should fire."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Frames 0-2: track is outside boundary
        outside_track = make_track(
            track_id=1,
            position=(90.0, 45.0),
            velocity=(5.0, 2.0),
        )

        all_events = []
        for frame in range(3):
            events = detector.update([outside_track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Frame 3 onward: track returns inside
        inside_track = make_track(
            track_id=1,
            position=(200.0, 200.0),
            velocity=(3.0, 1.0),
        )

        for frame in range(3, 10):
            events = detector.update([inside_track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # No pocket event should have been generated
        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 0

    def test_exit_counter_resets_on_return(self):
        """Exit counter resets when ball returns inside, so a second brief exit also doesn't fire."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        outside_track = make_track(track_id=1, position=(90.0, 45.0), velocity=(5.0, 2.0))
        inside_track = make_track(track_id=1, position=(500.0, 300.0), velocity=(1.0, 0.0))

        all_events = []

        # First exit: 4 frames outside (below threshold of 5)
        for frame in range(4):
            events = detector.update([outside_track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Return inside for 3 frames
        for frame in range(4, 7):
            events = detector.update([inside_track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Second exit: 4 frames outside again (counter should have reset)
        for frame in range(7, 11):
            events = detector.update([outside_track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # No pocket event should fire (never reached 5 consecutive frames outside)
        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 0

    def test_exactly_at_threshold_fires_event(self):
        """Track outside for exactly min_exit_frames (5) should fire the event."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        track = make_track(
            track_id=1,
            position=(90.0, 45.0),
            velocity=(5.0, 2.0),  # Toward corner_tl
        )

        all_events = []
        # Exactly 5 frames outside
        for frame in range(5):
            events = detector.update([track], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 1
        assert pocket_events[0].frame_id == 4  # 0-indexed, 5th frame


# ---------------------------------------------------------------------------
# Integration Test: Collision Event Detection Accuracy
# ---------------------------------------------------------------------------

class TestCollisionEventAccuracy:
    """Integration tests verifying collision events are detected correctly."""

    def test_collision_detected_when_within_threshold(self):
        """Two balls within collision_threshold and approaching generate a collision event."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Distance between (400, 300) and (430, 300) = 30 < threshold 35
        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(430.0, 300.0), velocity=(-5.0, 0.0))

        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 1

        event = collision_events[0]
        assert event.track_id_1 == 1
        assert event.track_id_2 == 2
        assert event.frame_id == 0
        # Midpoint
        assert event.position == (415.0, 300.0)

    def test_no_collision_when_beyond_threshold(self):
        """Two balls beyond collision_threshold don't generate a collision event."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Distance = 50 > threshold 35
        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(450.0, 300.0), velocity=(-5.0, 0.0))

        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 0

    def test_no_collision_when_moving_apart(self):
        """Two balls within threshold but moving apart don't generate a collision event."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Distance = 30 < threshold 35, but moving apart
        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(-5.0, 0.0))
        track2 = make_track(track_id=2, position=(430.0, 300.0), velocity=(5.0, 0.0))

        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 0

    def test_collision_at_correct_timestamp(self):
        """Collision event records the correct timestamp and frame_id."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        track1 = make_track(track_id=3, position=(500.0, 250.0), velocity=(4.0, 0.0))
        track2 = make_track(track_id=4, position=(525.0, 250.0), velocity=(-4.0, 0.0))

        events = detector.update([track1, track2], frame_id=150, timestamp=5.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 1
        assert collision_events[0].frame_id == 150
        assert collision_events[0].timestamp == 5.0

    def test_multiple_collisions_same_frame(self):
        """Multiple independent collision pairs detected in the same frame."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Pair 1: tracks 1 and 2
        track1 = make_track(track_id=1, position=(200.0, 200.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(225.0, 200.0), velocity=(-5.0, 0.0))

        # Pair 2: tracks 3 and 4 (far from pair 1)
        track3 = make_track(track_id=3, position=(800.0, 400.0), velocity=(0.0, 5.0))
        track4 = make_track(track_id=4, position=(800.0, 425.0), velocity=(0.0, -5.0))

        events = detector.update([track1, track2, track3, track4], frame_id=0, timestamp=0.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 2

        pairs = {(e.track_id_1, e.track_id_2) for e in collision_events}
        assert (1, 2) in pairs
        assert (3, 4) in pairs


# ---------------------------------------------------------------------------
# Integration Test: Collision Duplicate Suppression
# ---------------------------------------------------------------------------

class TestCollisionDuplicateSuppression:
    """Verify that the same collision is only reported once within the history window."""

    def test_same_collision_not_reported_twice(self):
        """Same pair within threshold across consecutive frames only fires once."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(430.0, 300.0), velocity=(-5.0, 0.0))

        all_collision_events = []
        for frame in range(10):
            events = detector.update([track1, track2], frame_id=frame, timestamp=frame / 30.0)
            collision_events = [e for e in events if isinstance(e, CollisionEvent)]
            all_collision_events.extend(collision_events)

        # Only one collision event across all 10 frames
        assert len(all_collision_events) == 1
        assert all_collision_events[0].frame_id == 0

    def test_collision_reported_again_after_history_expires(self):
        """After the history window (10 frames), the same collision can be reported again."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(430.0, 300.0), velocity=(-5.0, 0.0))

        all_collision_events = []
        # Run for 12 frames — history window is 10 frames
        for frame in range(12):
            events = detector.update([track1, track2], frame_id=frame, timestamp=frame / 30.0)
            collision_events = [e for e in events if isinstance(e, CollisionEvent)]
            all_collision_events.extend(collision_events)

        # Should have 2 collision events: one at frame 0, one at frame 10
        assert len(all_collision_events) == 2
        assert all_collision_events[0].frame_id == 0
        assert all_collision_events[1].frame_id == 10

    def test_different_pairs_not_suppressed(self):
        """Collisions between different pairs are independent and not suppressed."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Frame 0: collision between tracks 1 and 2
        track1 = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        track2 = make_track(track_id=2, position=(430.0, 300.0), velocity=(-5.0, 0.0))

        events_frame0 = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert len([e for e in events_frame0 if isinstance(e, CollisionEvent)]) == 1

        # Frame 1: collision between tracks 3 and 4 (different pair)
        track3 = make_track(track_id=3, position=(700.0, 400.0), velocity=(5.0, 0.0))
        track4 = make_track(track_id=4, position=(730.0, 400.0), velocity=(-5.0, 0.0))

        events_frame1 = detector.update([track3, track4], frame_id=1, timestamp=1 / 30.0)
        collision_events = [e for e in events_frame1 if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 1
        assert collision_events[0].track_id_1 == 3
        assert collision_events[0].track_id_2 == 4


# ---------------------------------------------------------------------------
# Integration Test: Combined Pocket + Collision Scenario
# ---------------------------------------------------------------------------

class TestCombinedEventScenario:
    """End-to-end scenario with both pocket and collision events in one sequence."""

    def test_collision_then_pocket_sequence(self):
        """Simulate a cue ball hitting an object ball, which then gets pocketed.

        Ground truth timeline:
        - Frame 0: Collision between cue (track 0) and object ball (track 1)
        - Frames 0-9: Object ball moves toward pocket (inside table)
        - Frames 10-14: Object ball exits table boundary (5 frames outside → pocket event at frame 14)
        """
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        all_events = []

        # Frame 0: Collision — cue ball and object ball close and approaching
        cue_ball = make_track(track_id=0, position=(400.0, 300.0), velocity=(8.0, 0.0))
        obj_ball = make_track(track_id=1, position=(425.0, 300.0), velocity=(-2.0, 0.0))

        events = detector.update([cue_ball, obj_ball], frame_id=0, timestamp=0.0)
        all_events.extend(events)

        # Frames 1-9: Object ball moving toward corner_tr, still inside table
        # Cue ball slows down, stays inside
        for frame in range(1, 10):
            cue_ball_moving = make_track(
                track_id=0,
                position=(400.0 + frame * 2, 300.0),
                velocity=(2.0, 0.0),
            )
            obj_ball_moving = make_track(
                track_id=1,
                position=(500.0 + frame * 60, 55.0),  # Moving toward corner_tr
                velocity=(60.0, -1.0),
            )
            events = detector.update([cue_ball_moving, obj_ball_moving], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Frames 10-14: Object ball exits table boundary (x > 1100)
        for frame in range(10, 15):
            cue_ball_rest = make_track(
                track_id=0,
                position=(420.0, 300.0),
                velocity=(0.0, 0.0),
            )
            obj_ball_exit = make_track(
                track_id=1,
                position=(1110.0, 48.0),  # Outside boundary, near corner_tr
                velocity=(-3.0, 1.0),     # Moving toward pocket at (1100, 50)
            )
            events = detector.update([cue_ball_rest, obj_ball_exit], frame_id=frame, timestamp=frame / 30.0)
            all_events.extend(events)

        # Verify collision event at frame 0
        collision_events = [e for e in all_events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 1
        assert collision_events[0].frame_id == 0
        assert collision_events[0].track_id_1 == 0
        assert collision_events[0].track_id_2 == 1

        # Verify pocket event at frame 14 (5 consecutive frames outside: 10,11,12,13,14)
        pocket_events = [e for e in all_events if isinstance(e, PocketEvent)]
        assert len(pocket_events) == 1
        assert pocket_events[0].frame_id == 14
        assert pocket_events[0].track_id == 1
        assert pocket_events[0].pocket_location == "corner_tr"

    def test_inactive_tracks_excluded_from_collision_detection(self):
        """Inactive tracks should not participate in collision detection."""
        detector = EventDetector(table_bounds=TABLE_CONFIG)

        # Active track
        active_track = make_track(track_id=1, position=(400.0, 300.0), velocity=(5.0, 0.0))
        # Inactive track close to active track
        inactive_track = make_track(
            track_id=2, position=(425.0, 300.0), velocity=(-5.0, 0.0), is_active=False
        )

        events = detector.update([active_track, inactive_track], frame_id=0, timestamp=0.0)

        collision_events = [e for e in events if isinstance(e, CollisionEvent)]
        assert len(collision_events) == 0
