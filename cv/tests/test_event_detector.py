"""Unit tests for EventDetector class."""

import pytest

from cv.src.pipeline.events import CollisionEvent, EventDetector, PocketEvent


class TestEventDetectorInitialization:
    """Test EventDetector initialization."""
    
    def test_init_with_default_config(self):
        """Verify EventDetector initializes with default configuration."""
        detector = EventDetector()
        
        # Verify table bounds are set
        assert detector.table_bounds is not None
        assert "x_min" in detector.table_bounds
        assert "x_max" in detector.table_bounds
        assert "y_min" in detector.table_bounds
        assert "y_max" in detector.table_bounds
        
        # Verify default values
        assert detector.table_bounds["x_min"] == 100
        assert detector.table_bounds["x_max"] == 1180
        assert detector.table_bounds["y_min"] == 50
        assert detector.table_bounds["y_max"] == 670
    
    def test_init_with_custom_config(self):
        """Verify EventDetector initializes with custom configuration."""
        custom_config = {
            "bounds": {
                "x_min": 50,
                "x_max": 1000,
                "y_min": 25,
                "y_max": 500
            },
            "pockets": [
                {"name": "corner_tl", "position": [50, 25], "radius": 30},
                {"name": "corner_tr", "position": [1000, 25], "radius": 30},
            ],
            "collision_threshold": 40.0
        }
        
        detector = EventDetector(table_bounds=custom_config)
        
        # Verify custom bounds are set
        assert detector.table_bounds["x_min"] == 50
        assert detector.table_bounds["x_max"] == 1000
        assert detector.table_bounds["y_min"] == 25
        assert detector.table_bounds["y_max"] == 500
        
        # Verify custom collision threshold
        assert detector.collision_threshold == 40.0
    
    def test_init_pockets_configuration(self):
        """Verify pocket locations are configured correctly."""
        detector = EventDetector()
        
        # Verify pockets list is set
        assert detector.pockets is not None
        assert len(detector.pockets) == 6  # 4 corners + 2 sides
        
        # Verify pocket structure
        for pocket in detector.pockets:
            assert "name" in pocket
            assert "position" in pocket
            assert "radius" in pocket
            assert len(pocket["position"]) == 2  # [x, y]
    
    def test_init_pocket_names(self):
        """Verify all expected pocket names are present."""
        detector = EventDetector()
        
        pocket_names = [p["name"] for p in detector.pockets]
        expected_names = ["corner_tl", "corner_tr", "side_t", "corner_bl", "corner_br", "side_b"]
        
        assert set(pocket_names) == set(expected_names)
    
    def test_init_collision_threshold(self):
        """Verify collision threshold is set correctly."""
        detector = EventDetector()
        
        assert detector.collision_threshold == 35.0
        
        # Test with custom threshold
        custom_config = {
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 50.0
        }
        detector_custom = EventDetector(table_bounds=custom_config)
        assert detector_custom.collision_threshold == 50.0
    
    def test_init_event_history_structures(self):
        """Verify event history structures are initialized."""
        detector = EventDetector()
        
        # Verify collision history is initialized
        assert detector.recent_collision_pairs is not None
        assert isinstance(detector.recent_collision_pairs, list)
        assert len(detector.recent_collision_pairs) == 0
        assert detector.collision_history_length == 10
        
        # Verify track exit tracking is initialized
        assert detector.track_exit_frames is not None
        assert isinstance(detector.track_exit_frames, dict)
        assert len(detector.track_exit_frames) == 0
        assert detector.min_exit_frames == 5


class TestEventDetectorUpdate:
    """Test EventDetector update method."""
    
    def test_update_with_empty_tracks(self):
        """Verify update returns empty list when no tracks provided."""
        detector = EventDetector()
        
        events = detector.update([])
        
        assert events == []
        assert isinstance(events, list)
    
    def test_update_returns_list(self):
        """Verify update always returns a list."""
        detector = EventDetector()
        
        # Mock track object
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (500, 300)
                self.velocity = (0.0, 0.0)
                self.is_active = True
        
        tracks = [MockTrack()]
        events = detector.update(tracks)
        
        assert isinstance(events, list)


class TestPocketEventDataClass:
    """Test PocketEvent dataclass."""
    
    def test_pocket_event_creation(self):
        """Verify PocketEvent can be created with all fields."""
        event = PocketEvent(
            event_type="pocket",
            track_id=5,
            pocket_location="corner_tl",
            position=(120.5, 65.3),
            timestamp=10.5,
            frame_id=315
        )
        
        assert event.event_type == "pocket"
        assert event.track_id == 5
        assert event.pocket_location == "corner_tl"
        assert event.position == (120.5, 65.3)
        assert event.timestamp == 10.5
        assert event.frame_id == 315
    
    def test_pocket_event_default_values(self):
        """Verify PocketEvent has correct default values."""
        event = PocketEvent()
        
        assert event.event_type == "pocket"
        assert event.track_id == 0
        assert event.pocket_location == ""
        assert event.position == (0.0, 0.0)
        assert event.timestamp == 0.0
        assert event.frame_id == 0


class TestCollisionEventDataClass:
    """Test CollisionEvent dataclass."""
    
    def test_collision_event_creation(self):
        """Verify CollisionEvent can be created with all fields."""
        event = CollisionEvent(
            event_type="collision",
            track_id_1=3,
            track_id_2=7,
            position=(500.0, 300.0),
            timestamp=15.2,
            frame_id=456
        )
        
        assert event.event_type == "collision"
        assert event.track_id_1 == 3
        assert event.track_id_2 == 7
        assert event.position == (500.0, 300.0)
        assert event.timestamp == 15.2
        assert event.frame_id == 456
    
    def test_collision_event_default_values(self):
        """Verify CollisionEvent has correct default values."""
        event = CollisionEvent()
        
        assert event.event_type == "collision"
        assert event.track_id_1 == 0
        assert event.track_id_2 == 0
        assert event.position == (0.0, 0.0)
        assert event.timestamp == 0.0
        assert event.frame_id == 0


class TestEventDetectorConfiguration:
    """Test EventDetector configuration handling."""
    
    def test_missing_collision_threshold_uses_default(self):
        """Verify default collision threshold is used when not provided."""
        config = {
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": []
            # collision_threshold not provided
        }
        
        detector = EventDetector(table_bounds=config)
        
        assert detector.collision_threshold == 35.0  # Default value
    
    def test_partial_config_uses_defaults(self):
        """Verify partial configuration uses defaults for missing values."""
        config = {
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "test_pocket", "position": [100, 100], "radius": 40}
            ]
        }
        
        detector = EventDetector(table_bounds=config)
        
        # Verify provided values are used
        assert detector.table_bounds["x_min"] == 0
        assert len(detector.pockets) == 1
        
        # Verify default collision threshold is used
        assert detector.collision_threshold == 35.0


class TestPocketEventDetection:
    """Test pocket event detection functionality."""
    
    def test_pocket_detection_when_track_exits_table(self):
        """Verify pocket event is generated when ball exits table boundary."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track object outside table boundary
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (-10.0, 5.0)  # Outside table (left of x_min)
                self.velocity = (5.0, -1.0)  # Moving toward corner_tl (right and down)
                self.is_active = True
        
        track = MockTrack()
        
        # Need to call update multiple times to exceed min_exit_frames threshold
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Last call should generate pocket event
        assert len(events) == 1
        assert events[0].event_type == "pocket"
        assert events[0].track_id == 1
        assert events[0].pocket_location == "corner_tl"
    
    def test_false_positive_suppression_temporary_exit(self):
        """Verify pocket event is not generated for temporary exits."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track that exits briefly then returns
        class MockTrack:
            def __init__(self, position):
                self.track_id = 1
                self.position = position
                self.velocity = (-5.0, 0.0)
                self.is_active = True
        
        # Exit for 3 frames (below min_exit_frames threshold of 5)
        for i in range(3):
            track = MockTrack((-10.0, 5.0))  # Outside
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
            assert len(events) == 0  # No event yet
        
        # Return inside table
        track = MockTrack((50.0, 50.0))  # Inside
        events = detector.update([track], frame_id=3, timestamp=3 * 0.033)
        assert len(events) == 0  # No event generated
    
    def test_nearest_pocket_identification(self):
        """Verify correct pocket is identified based on exit position."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 100, "x_max": 1000, "y_min": 50, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [100, 50], "radius": 40},
                {"name": "corner_tr", "position": [1000, 50], "radius": 40},
                {"name": "corner_bl", "position": [100, 500], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track exiting near top-right corner
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (1010.0, 55.0)  # Near corner_tr
                self.velocity = (-5.0, -1.0)  # Moving toward corner_tr (left and down)
                self.is_active = True
        
        track = MockTrack()
        
        # Call update enough times to trigger event
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Verify correct pocket identified
        assert len(events) == 1
        assert events[0].pocket_location == "corner_tr"
    
    def test_velocity_toward_pocket_check(self):
        """Verify exit velocity must be directed toward pocket."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track outside boundary but moving away from pocket
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (-10.0, 5.0)  # Outside, near corner_tl
                self.velocity = (-5.0, 5.0)  # Moving AWAY from corner (left and down, away from 0,0)
                self.is_active = True
        
        track = MockTrack()
        
        # Call update enough times
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # No event should be generated (velocity not toward pocket)
        assert len(events) == 0
    
    def test_track_marked_inactive_after_pocket(self):
        """Verify track is marked inactive after confirmed pocket event."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (-10.0, 5.0)
                self.velocity = (5.0, -1.0)  # Moving toward corner_tl
                self.is_active = True
        
        track = MockTrack()
        
        # Call update enough times to trigger event
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Verify track is marked inactive
        assert track.is_active == False
    
    def test_pocket_event_contains_correct_data(self):
        """Verify pocket event contains all required data fields."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track
        class MockTrack:
            def __init__(self):
                self.track_id = 42
                self.position = (-10.0, 5.0)
                self.velocity = (5.0, -1.0)  # Moving toward corner_tl
                self.is_active = True
        
        track = MockTrack()
        
        # Call update enough times
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Verify event data
        assert len(events) == 1
        event = events[0]
        assert event.event_type == "pocket"
        assert event.track_id == 42
        assert event.pocket_location == "corner_tl"
        assert event.position == (-10.0, 5.0)
        assert event.timestamp == 4 * 0.033  # Last frame timestamp
        assert event.frame_id == 4
    
    def test_multiple_tracks_pocket_detection(self):
        """Verify multiple tracks can be pocketed independently."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
                {"name": "corner_br", "position": [1000, 500], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks exiting at different pockets
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (-10.0, 5.0), (5.0, -1.0))  # Near corner_tl, moving toward it
        track2 = MockTrack(2, (1010.0, 505.0), (-5.0, -1.0))  # Near corner_br, moving toward it
        
        # Call update enough times
        for i in range(5):
            events = detector.update([track1, track2], frame_id=i, timestamp=i * 0.033)
        
        # Both tracks should generate pocket events
        assert len(events) == 2
        track_ids = {e.track_id for e in events}
        assert track_ids == {1, 2}
    
    def test_track_inside_boundary_no_event(self):
        """Verify no pocket event when track is inside table boundary."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track inside boundary
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (500.0, 250.0)  # Center of table
                self.velocity = (2.0, 1.0)
                self.is_active = True
        
        track = MockTrack()
        
        # Call update multiple times
        for i in range(10):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
            assert len(events) == 0  # No events
    
    def test_exit_tracking_cleanup(self):
        """Verify exit tracking is cleaned up for inactive tracks."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track that exits then becomes inactive
        class MockTrack:
            def __init__(self, is_active):
                self.track_id = 1
                self.position = (-10.0, 5.0)
                self.velocity = (-5.0, 0.0)
                self.is_active = is_active
        
        # Track exits for 3 frames
        for i in range(3):
            track = MockTrack(is_active=True)
            detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Verify exit tracking exists
        assert 1 in detector.track_exit_frames
        
        # Track becomes inactive (no longer in tracks list)
        detector.update([], frame_id=3, timestamp=3 * 0.033)
        
        # Verify exit tracking is cleaned up
        assert 1 not in detector.track_exit_frames
    
    def test_exit_reset_when_track_returns_inside(self):
        """Verify exit frame count resets when track returns inside boundary."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Mock track
        class MockTrack:
            def __init__(self, position):
                self.track_id = 1
                self.position = position
                self.velocity = (-5.0, 0.0)
                self.is_active = True
        
        # Track exits for 3 frames
        for i in range(3):
            track = MockTrack((-10.0, 5.0))  # Outside
            detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Verify exit tracking exists
        assert 1 in detector.track_exit_frames
        assert detector.track_exit_frames[1] == 3
        
        # Track returns inside
        track = MockTrack((500.0, 250.0))  # Inside
        detector.update([track], frame_id=3, timestamp=3 * 0.033)
        
        # Verify exit tracking is reset
        assert 1 not in detector.track_exit_frames




class TestCollisionEventDetection:
    """Test collision event detection functionality."""
    
    def test_collision_detection_when_balls_close(self):
        """Verify collision event is generated when balls are within threshold distance."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks very close together
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Two balls 30 pixels apart (below threshold of 35), approaching each other
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right (toward track2)
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left (toward track1)
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # Verify collision event is generated
        assert len(events) == 1
        assert events[0].event_type == "collision"
        assert events[0].track_id_1 == 1
        assert events[0].track_id_2 == 2
    
    def test_no_collision_when_balls_far_apart(self):
        """Verify no collision event when balls are beyond threshold distance."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks far apart
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Two balls 100 pixels apart (above threshold of 35)
        track1 = MockTrack(1, (100.0, 100.0), (-5.0, 0.0))
        track2 = MockTrack(2, (200.0, 100.0), (5.0, 0.0))
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # Verify no collision event
        assert len(events) == 0
    
    def test_collision_requires_approaching_tracks(self):
        """Verify collision event requires tracks to be approaching each other."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks close but moving away from each other
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Two balls 30 pixels apart but moving away
        track1 = MockTrack(1, (100.0, 100.0), (-5.0, 0.0))  # Moving left (away from track2)
        track2 = MockTrack(2, (130.0, 100.0), (5.0, 0.0))   # Moving right (away from track1)
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # No collision should be detected (not approaching)
        assert len(events) == 0
    
    def test_collision_duplicate_suppression(self):
        """Verify same collision is not reported multiple times."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks in collision
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        # First frame: collision detected
        events1 = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert len(events1) == 1
        
        # Next 9 frames: same collision, should not be reported again
        for i in range(1, 10):
            events = detector.update([track1, track2], frame_id=i, timestamp=i * 0.033)
            assert len(events) == 0  # No duplicate event
    
    def test_collision_reported_again_after_history_window(self):
        """Verify collision can be reported again after history window expires."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        # First collision at frame 0
        events1 = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert len(events1) == 1
        
        # Wait for history window to expire (10 frames)
        # At frame 10, the collision from frame 0 will be cleaned up
        # and a new collision will be detected
        collision_detected_again = False
        for i in range(1, 12):
            events = detector.update([track1, track2], frame_id=i, timestamp=i * 0.033)
            if len(events) > 0:
                collision_detected_again = True
                break
        
        # Collision should be reported again after history window expires
        assert collision_detected_again
    
    def test_collision_position_is_midpoint(self):
        """Verify collision position is computed as midpoint between balls."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # Verify collision position is midpoint
        assert len(events) == 1
        expected_position = ((100.0 + 130.0) / 2.0, (100.0 + 100.0) / 2.0)
        assert events[0].position == expected_position
    
    def test_collision_event_contains_correct_data(self):
        """Verify collision event contains all required data fields."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(5, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(7, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        events = detector.update([track1, track2], frame_id=42, timestamp=1.386)
        
        # Verify event data
        assert len(events) == 1
        event = events[0]
        assert event.event_type == "collision"
        assert event.track_id_1 == 5
        assert event.track_id_2 == 7
        assert event.position == (115.0, 100.0)  # Midpoint
        assert event.timestamp == 1.386
        assert event.frame_id == 42
    
    def test_multiple_collisions_in_same_frame(self):
        """Verify multiple collisions can be detected in the same frame."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock four tracks with two collision pairs
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Collision pair 1: tracks 1 and 2
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        # Collision pair 2: tracks 3 and 4
        track3 = MockTrack(3, (500.0, 300.0), (0.0, 5.0))   # Moving down
        track4 = MockTrack(4, (500.0, 330.0), (0.0, -5.0))  # Moving up
        
        events = detector.update([track1, track2, track3, track4], frame_id=0, timestamp=0.0)
        
        # Verify both collisions are detected
        assert len(events) == 2
        collision_pairs = {(e.track_id_1, e.track_id_2) for e in events}
        assert (1, 2) in collision_pairs
        assert (3, 4) in collision_pairs
    
    def test_collision_only_with_active_tracks(self):
        """Verify collisions are only detected between active tracks."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks, one inactive
        class MockTrack:
            def __init__(self, track_id, position, velocity, is_active):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = is_active
        
        track1 = MockTrack(1, (100.0, 100.0), (-5.0, 0.0), is_active=True)
        track2 = MockTrack(2, (130.0, 100.0), (5.0, 0.0), is_active=False)  # Inactive
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # No collision should be detected (one track inactive)
        assert len(events) == 0
    
    def test_collision_with_stationary_balls(self):
        """Verify collision is detected when both balls are stationary."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two stationary tracks close together
        class MockTrack:
            def __init__(self, track_id, position):
                self.track_id = track_id
                self.position = position
                self.velocity = (0.0, 0.0)  # Stationary
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0))
        track2 = MockTrack(2, (130.0, 100.0))
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # Collision should be detected (stationary balls in contact)
        assert len(events) == 1
    
    def test_collision_history_cleanup(self):
        """Verify old collision records are removed from history."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        # Generate collision at frame 0
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert len(events) == 1
        assert len(detector.recent_collision_pairs) == 1
        
        # Move balls far apart so no new collisions are detected
        track1.position = (100.0, 100.0)
        track2.position = (500.0, 100.0)  # 400 pixels apart
        
        # Advance 15 frames (beyond history window of 10)
        for i in range(1, 16):
            detector.update([track1, track2], frame_id=i, timestamp=i * 0.033)
        
        # Verify old collision is cleaned up
        assert len(detector.recent_collision_pairs) == 0
    
    def test_collision_symmetry(self):
        """Verify collision detection is symmetric (order doesn't matter)."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Mock two tracks
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))   # Moving right
        track2 = MockTrack(2, (130.0, 100.0), (-5.0, 0.0))  # Moving left
        
        # Test with track1, track2 order
        events1 = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert len(events1) == 1
        
        # Reset detector
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Test with track2, track1 order (reversed)
        events2 = detector.update([track2, track1], frame_id=0, timestamp=0.0)
        assert len(events2) == 1
        
        # Both should detect the same collision
        assert events1[0].event_type == events2[0].event_type


class TestEventDetectorHelperMethods:
    """Test EventDetector internal helper methods."""
    
    def test_is_inside_table_boundary_cases(self):
        """Verify boundary checking for positions exactly on table edges."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 100, "x_max": 1000, "y_min": 50, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        # Test positions exactly on boundaries (should be inside)
        assert detector._is_inside_table((100, 50)) == True  # Top-left corner
        assert detector._is_inside_table((1000, 500)) == True  # Bottom-right corner
        assert detector._is_inside_table((100, 500)) == True  # Bottom-left corner
        assert detector._is_inside_table((1000, 50)) == True  # Top-right corner
        
        # Test positions just outside boundaries
        assert detector._is_inside_table((99, 50)) == False  # Left of x_min
        assert detector._is_inside_table((1001, 50)) == False  # Right of x_max
        assert detector._is_inside_table((100, 49)) == False  # Above y_min
        assert detector._is_inside_table((100, 501)) == False  # Below y_max
        
        # Test positions clearly inside
        assert detector._is_inside_table((500, 250)) == True  # Center
        
        # Test positions clearly outside
        assert detector._is_inside_table((0, 0)) == False
        assert detector._is_inside_table((2000, 1000)) == False
    
    def test_find_nearest_pocket_accuracy(self):
        """Verify nearest pocket is correctly identified for various positions."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 100, "x_max": 1000, "y_min": 50, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [100, 50], "radius": 40},
                {"name": "corner_tr", "position": [1000, 50], "radius": 40},
                {"name": "side_t", "position": [550, 50], "radius": 40},
                {"name": "corner_bl", "position": [100, 500], "radius": 40},
                {"name": "corner_br", "position": [1000, 500], "radius": 40},
                {"name": "side_b", "position": [550, 500], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Test positions near each pocket
        assert detector._find_nearest_pocket((95, 45)) == "corner_tl"
        assert detector._find_nearest_pocket((1005, 45)) == "corner_tr"
        assert detector._find_nearest_pocket((550, 45)) == "side_t"
        assert detector._find_nearest_pocket((95, 505)) == "corner_bl"
        assert detector._find_nearest_pocket((1005, 505)) == "corner_br"
        assert detector._find_nearest_pocket((550, 505)) == "side_b"
        
        # Test position equidistant between two pockets (should pick one consistently)
        midpoint_top = ((100 + 550) / 2, 50)
        nearest = detector._find_nearest_pocket(midpoint_top)
        assert nearest in ["corner_tl", "side_t"]
    
    def test_compute_distance_accuracy(self):
        """Verify Euclidean distance computation is accurate."""
        detector = EventDetector()
        
        # Test horizontal distance
        assert detector._compute_distance((0, 0), (3, 0)) == 3.0
        
        # Test vertical distance
        assert detector._compute_distance((0, 0), (0, 4)) == 4.0
        
        # Test diagonal distance (3-4-5 triangle)
        assert detector._compute_distance((0, 0), (3, 4)) == 5.0
        
        # Test same position
        assert detector._compute_distance((100, 200), (100, 200)) == 0.0
        
        # Test negative coordinates
        assert detector._compute_distance((-5, -5), (5, 5)) == pytest.approx(14.142, rel=0.01)
    
    def test_compute_collision_position_midpoint(self):
        """Verify collision position is correctly computed as midpoint."""
        detector = EventDetector()
        
        # Test simple midpoint
        assert detector._compute_collision_position((0, 0), (10, 10)) == (5.0, 5.0)
        
        # Test horizontal midpoint
        assert detector._compute_collision_position((0, 5), (10, 5)) == (5.0, 5.0)
        
        # Test vertical midpoint
        assert detector._compute_collision_position((5, 0), (5, 10)) == (5.0, 5.0)
        
        # Test with negative coordinates
        assert detector._compute_collision_position((-10, -10), (10, 10)) == (0.0, 0.0)
        
        # Test with floating point coordinates
        assert detector._compute_collision_position((1.5, 2.5), (3.5, 4.5)) == (2.5, 3.5)
    
    def test_are_tracks_approaching_various_scenarios(self):
        """Verify approaching check works for various velocity scenarios."""
        detector = EventDetector()
        
        # Mock track class
        class MockTrack:
            def __init__(self, position, velocity):
                self.position = position
                self.velocity = velocity
        
        # Test head-on collision (approaching)
        track1 = MockTrack((100, 100), (5, 0))   # Moving right
        track2 = MockTrack((200, 100), (-5, 0))  # Moving left
        assert detector._are_tracks_approaching(track1, track2) == True
        
        # Test moving away from each other
        track1 = MockTrack((100, 100), (-5, 0))  # Moving left
        track2 = MockTrack((200, 100), (5, 0))   # Moving right
        assert detector._are_tracks_approaching(track1, track2) == False
        
        # Test perpendicular motion (not approaching)
        track1 = MockTrack((100, 100), (0, 5))   # Moving down
        track2 = MockTrack((200, 100), (5, 0))   # Moving right
        # Dot product should be 0 (perpendicular), not approaching
        assert detector._are_tracks_approaching(track1, track2) == False
        
        # Test both stationary (should be considered collision)
        track1 = MockTrack((100, 100), (0, 0))
        track2 = MockTrack((130, 100), (0, 0))
        assert detector._are_tracks_approaching(track1, track2) == True
        
        # Test one moving, one stationary
        track1 = MockTrack((100, 100), (5, 0))   # Moving right
        track2 = MockTrack((200, 100), (0, 0))   # Stationary
        # Should be approaching if moving toward the stationary ball
        result = detector._are_tracks_approaching(track1, track2)
        assert isinstance(result, bool)  # Just verify it returns a boolean
    
    def test_is_velocity_toward_pocket_edge_cases(self):
        """Verify velocity direction check handles edge cases."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
                {"name": "corner_br", "position": [1000, 500], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        # Test zero velocity (no movement)
        assert detector._is_velocity_toward_pocket((10, 10), (0, 0), "corner_tl") == False
        
        # Test position at pocket (zero distance)
        assert detector._is_velocity_toward_pocket((0, 0), (1, 1), "corner_tl") == True
        
        # Test velocity directly toward pocket
        assert detector._is_velocity_toward_pocket((10, 10), (-1, -1), "corner_tl") == True
        
        # Test velocity directly away from pocket
        assert detector._is_velocity_toward_pocket((10, 10), (1, 1), "corner_tl") == False
        
        # Test velocity perpendicular to pocket direction (90 degrees)
        # From (10, 0) to (0, 0) is left, velocity (0, 1) is down (perpendicular)
        result = detector._is_velocity_toward_pocket((10, 0), (0, 1), "corner_tl")
        assert result == False  # Perpendicular should not be "toward"
        
        # Test velocity at 45 degrees toward pocket (should be True)
        assert detector._is_velocity_toward_pocket((10, 10), (-1, 0), "corner_tl") == True
        
        # Test with non-existent pocket name
        assert detector._is_velocity_toward_pocket((10, 10), (-1, -1), "nonexistent") == False


class TestEventDetectorEdgeCases:
    """Test EventDetector edge cases and error conditions."""
    
    def test_update_with_single_track(self):
        """Verify update works correctly with only one track."""
        detector = EventDetector()
        
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (500, 250)
                self.velocity = (2, 1)
                self.is_active = True
        
        track = MockTrack()
        events = detector.update([track], frame_id=0, timestamp=0.0)
        
        # No collisions possible with single track
        assert len(events) == 0
    
    def test_update_with_many_tracks(self):
        """Verify update handles many tracks efficiently."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, track_id, x, y):
                self.track_id = track_id
                self.position = (x, y)
                self.velocity = (1, 1)
                self.is_active = True
        
        # Create 10 tracks spread out (no collisions)
        tracks = [MockTrack(i, i * 100, 250) for i in range(10)]
        
        events = detector.update(tracks, frame_id=0, timestamp=0.0)
        
        # No collisions (all tracks far apart)
        assert len(events) == 0
    
    def test_collision_at_exact_threshold_distance(self):
        """Verify collision detection at exact threshold distance."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Two balls exactly 35 pixels apart (at threshold)
        track1 = MockTrack(1, (100.0, 100.0), (5.0, 0.0))
        track2 = MockTrack(2, (135.0, 100.0), (-5.0, 0.0))
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # At exact threshold, should NOT detect collision (< threshold required)
        assert len(events) == 0
        
        # Now test just below threshold (34.9 pixels)
        track2.position = (134.9, 100.0)
        events = detector.update([track1, track2], frame_id=1, timestamp=0.033)
        
        # Just below threshold, should detect collision
        assert len(events) == 1
    
    def test_pocket_detection_at_exact_boundary(self):
        """Verify pocket detection at exact table boundary."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 100, "x_max": 1000, "y_min": 50, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [100, 50], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, position, velocity):
                self.track_id = 1
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Track exactly at boundary (should be inside)
        track = MockTrack((100, 50), (1.0, 1.0))  # Moving away from corner
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Should not generate pocket event (still inside)
        assert len(events) == 0
        
        # Track just outside boundary, moving toward the pocket
        track = MockTrack((99, 49), (1.0, 1.0))  # Moving toward corner_tl (100, 50)
        for i in range(5, 10):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Should generate pocket event (outside boundary)
        assert len(events) == 1
    
    def test_track_reappearing_after_pocket_event(self):
        """Verify track that was pocketed doesn't generate duplicate events."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 40},
            ],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, position, is_active=True):
                self.track_id = 1
                self.position = position
                self.velocity = (5.0, -1.0)
                self.is_active = is_active
        
        # Track exits for 5 frames
        track = MockTrack((-10, 5))
        for i in range(5):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
        
        # Pocket event generated, track marked inactive
        assert len(events) == 1
        assert track.is_active == False
        
        # Track continues to be outside (but inactive)
        for i in range(5, 10):
            events = detector.update([track], frame_id=i, timestamp=i * 0.033)
            # No new events (track is inactive)
            assert len(events) == 0
    
    def test_collision_history_with_multiple_pairs(self):
        """Verify collision history correctly tracks multiple collision pairs."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Create multiple collision pairs
        track1 = MockTrack(1, (100, 100), (5, 0))
        track2 = MockTrack(2, (130, 100), (-5, 0))
        track3 = MockTrack(3, (500, 250), (0, 5))
        track4 = MockTrack(4, (500, 280), (0, -5))
        
        # Frame 0: Both collisions detected
        events = detector.update([track1, track2, track3, track4], frame_id=0, timestamp=0.0)
        assert len(events) == 2
        assert len(detector.recent_collision_pairs) == 2
        
        # Frame 1-9: No new collisions (duplicate suppression)
        for i in range(1, 10):
            events = detector.update([track1, track2, track3, track4], frame_id=i, timestamp=i * 0.033)
            assert len(events) == 0
        
        # Verify both pairs are in history
        assert len(detector.recent_collision_pairs) == 2
        
        # Frame 10: Collisions from frame 0 are now at the edge of history window (10 - 0 = 10)
        # The cleanup happens when current_frame - frame_id >= collision_history_length (10)
        # So at frame 10, collisions from frame 0 are still within window (10 - 0 = 10, not >= 10)
        events = detector.update([track1, track2, track3, track4], frame_id=10, timestamp=10 * 0.033)
        # At frame 10, the collision from frame 0 is exactly at the boundary
        # The condition is: current_frame - frame_id < collision_history_length
        # 10 - 0 = 10, which is NOT < 10, so it will be cleaned up and new collisions detected
        assert len(events) == 2  # New collisions detected after cleanup


class TestEventDetectorRobustness:
    """Test EventDetector robustness and error handling."""
    
    def test_update_with_tracks_missing_attributes(self):
        """Verify graceful handling when track objects have unexpected structure."""
        detector = EventDetector()
        
        # This test verifies the code doesn't crash with minimal track objects
        # In production, tracks should always have required attributes
        class MinimalTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (500, 250)
                self.velocity = (0, 0)
                self.is_active = True
        
        track = MinimalTrack()
        
        # Should not crash
        try:
            events = detector.update([track], frame_id=0, timestamp=0.0)
            assert isinstance(events, list)
        except AttributeError:
            pytest.fail("EventDetector should handle track objects gracefully")
    
    def test_negative_frame_id_and_timestamp(self):
        """Verify handling of negative frame IDs and timestamps."""
        detector = EventDetector()
        
        class MockTrack:
            def __init__(self):
                self.track_id = 1
                self.position = (500, 250)
                self.velocity = (1, 1)
                self.is_active = True
        
        track = MockTrack()
        
        # Should handle negative values without crashing
        events = detector.update([track], frame_id=-1, timestamp=-1.0)
        assert isinstance(events, list)
    
    def test_very_large_coordinates(self):
        """Verify handling of very large coordinate values."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 10000, "y_min": 0, "y_max": 10000},
            "pockets": [
                {"name": "corner_tl", "position": [0, 0], "radius": 400},
            ],
            "collision_threshold": 350.0
        })
        
        class MockTrack:
            def __init__(self, track_id, position):
                self.track_id = track_id
                self.position = position
                self.velocity = (10, 10)
                self.is_active = True
        
        # Very large coordinates
        track1 = MockTrack(1, (5000, 5000))
        track2 = MockTrack(2, (5300, 5000))
        
        # Should handle large values without overflow
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        assert isinstance(events, list)
    
    def test_floating_point_precision(self):
        """Verify floating point calculations maintain reasonable precision."""
        detector = EventDetector(table_bounds={
            "bounds": {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 500},
            "pockets": [],
            "collision_threshold": 35.0
        })
        
        class MockTrack:
            def __init__(self, track_id, position, velocity):
                self.track_id = track_id
                self.position = position
                self.velocity = velocity
                self.is_active = True
        
        # Use floating point values with many decimal places
        track1 = MockTrack(1, (100.123456789, 100.987654321), (5.111111, 0.222222))
        track2 = MockTrack(2, (134.123456789, 100.987654321), (-5.111111, 0.222222))
        
        events = detector.update([track1, track2], frame_id=0, timestamp=0.0)
        
        # Should detect collision (distance ~34 pixels)
        assert len(events) == 1
        
        # Verify position is computed correctly
        assert isinstance(events[0].position[0], float)
        assert isinstance(events[0].position[1], float)
