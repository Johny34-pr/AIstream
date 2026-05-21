"""Unit tests for the Ball Tracker module."""

import pytest
import numpy as np
from cv.src.pipeline.track import Tracker, Track
from cv.src.pipeline.detect import Detection


class TestTrackerInitialization:
    """Test tracker initialization and Kalman filter setup."""
    
    def test_tracker_initialization(self):
        """Verify tracker initializes with correct default parameters."""
        tracker = Tracker()
        
        # Verify initial state
        assert tracker.tracks == []
        assert tracker.next_track_id == 0
        
        # Verify Kalman filter parameters
        assert tracker.process_noise == 0.01
        assert tracker.measurement_noise == 0.1
        
        # Verify tracking parameters
        assert tracker.max_frames_to_skip == 30
        assert tracker.max_trajectory_length == 60
        assert tracker.min_iou_threshold == 0.3
        assert tracker.velocity_smoothing_window == 5
    
    def test_create_kalman_filter(self):
        """Verify Kalman filter is created with correct configuration."""
        tracker = Tracker()
        initial_position = (100.0, 200.0)
        
        kf = tracker._create_kalman_filter(initial_position)
        
        # Verify state dimensions
        assert kf.dim_x == 4  # State: [x, y, vx, vy]
        assert kf.dim_z == 2  # Measurement: [x, y]
        
        # Verify initial state
        assert kf.x[0] == initial_position[0]  # x position
        assert kf.x[1] == initial_position[1]  # y position
        assert kf.x[2] == 0.0  # vx (initially zero)
        assert kf.x[3] == 0.0  # vy (initially zero)
        
        # Verify state transition matrix (constant velocity model)
        expected_F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        np.testing.assert_array_equal(kf.F, expected_F)
        
        # Verify measurement matrix
        expected_H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        np.testing.assert_array_equal(kf.H, expected_H)
        
        # Verify process noise covariance
        expected_Q = np.eye(4) * 0.01
        np.testing.assert_array_equal(kf.Q, expected_Q)
        
        # Verify measurement noise covariance
        expected_R = np.eye(2) * 0.1
        np.testing.assert_array_equal(kf.R, expected_R)
        
        # Verify initial state covariance
        expected_P = np.eye(4) * 1.0
        np.testing.assert_array_equal(kf.P, expected_P)


class TestTrackerUpdate:
    """Test tracker update logic."""
    
    def test_update_with_empty_detections(self):
        """Verify tracker handles empty detection list."""
        tracker = Tracker()
        tracks = tracker.update([])
        
        # Should return empty list when no detections and no existing tracks
        assert tracks == []
    
    def test_compute_iou_no_overlap(self):
        """Verify IoU computation for non-overlapping boxes."""
        tracker = Tracker()
        bbox1 = (0, 0, 50, 50)
        bbox2 = (100, 100, 50, 50)
        
        iou = tracker._compute_iou(bbox1, bbox2)
        assert iou == 0.0
    
    def test_compute_iou_perfect_overlap(self):
        """Verify IoU computation for identical boxes."""
        tracker = Tracker()
        bbox1 = (100, 100, 50, 50)
        bbox2 = (100, 100, 50, 50)
        
        iou = tracker._compute_iou(bbox1, bbox2)
        assert iou == 1.0
    
    def test_compute_iou_partial_overlap(self):
        """Verify IoU computation for partially overlapping boxes."""
        tracker = Tracker()
        bbox1 = (0, 0, 50, 50)
        bbox2 = (25, 25, 50, 50)
        
        iou = tracker._compute_iou(bbox1, bbox2)
        
        # Intersection area: 25 * 25 = 625
        # Union area: 50*50 + 50*50 - 625 = 2500 + 2500 - 625 = 4375
        # IoU: 625 / 4375 ≈ 0.1429
        expected_iou = 625 / 4375
        assert abs(iou - expected_iou) < 0.001
    
    def test_bbox_from_position(self):
        """Verify bounding box creation from center position."""
        tracker = Tracker()
        position = (100.0, 200.0)
        avg_size = (50, 50)
        
        bbox = tracker._bbox_from_position(position, avg_size)
        
        # Expected: x = 100 - 25 = 75, y = 200 - 25 = 175
        assert bbox == (75, 175, 50, 50)
    
    def test_detection_to_position(self):
        """Verify position extraction from detection."""
        tracker = Tracker()
        detection = Detection(bbox=(100, 200, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        
        position = tracker._detection_to_position(detection)
        
        # Expected: x_center = 100 + 25 = 125, y_center = 200 + 25 = 225
        assert position == (125.0, 225.0)
    
    def test_create_new_track(self):
        """Verify new track creation from detection."""
        tracker = Tracker()
        detection = Detection(bbox=(100, 200, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        
        track = tracker._create_new_track(detection)
        
        # Verify track properties
        assert track.track_id == 0
        assert track.bbox == (100, 200, 50, 50)
        assert track.position == (125.0, 225.0)
        assert track.velocity == (0.0, 0.0)
        assert track.trajectory == [(125.0, 225.0)]
        assert track.confidence == 0.9
        assert track.frames_since_update == 0
        assert track.is_active == True
        assert track.kalman_filter is not None
        
        # Verify tracker state updated
        assert len(tracker.tracks) == 1
        assert tracker.next_track_id == 1
    
    def test_update_creates_tracks_for_new_detections(self):
        """Verify tracker creates new tracks for detections when no existing tracks."""
        tracker = Tracker()
        detections = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.8, class_id=1, frame_id=1),
        ]
        
        tracks = tracker.update(detections)
        
        # Should create 2 new tracks
        assert len(tracks) == 2
        assert tracks[0].track_id == 0
        assert tracks[1].track_id == 1
        assert tracks[0].position == (125.0, 125.0)
        assert tracks[1].position == (225.0, 225.0)
    
    def test_update_matches_tracks_to_detections(self):
        """Verify tracker matches existing tracks to new detections."""
        tracker = Tracker()
        
        # Frame 1: Create initial tracks
        detections_frame1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.8, class_id=1, frame_id=1),
        ]
        tracks_frame1 = tracker.update(detections_frame1)
        
        # Frame 2: Detections moved slightly (should match existing tracks)
        detections_frame2 = [
            Detection(bbox=(105, 105, 50, 50), confidence=0.9, class_id=0, frame_id=2),
            Detection(bbox=(205, 205, 50, 50), confidence=0.8, class_id=1, frame_id=2),
        ]
        tracks_frame2 = tracker.update(detections_frame2)
        
        # Should still have 2 tracks with same IDs
        assert len(tracks_frame2) == 2
        assert tracks_frame2[0].track_id == 0
        assert tracks_frame2[1].track_id == 1
        
        # frames_since_update should be reset to 0 for matched tracks
        assert tracks_frame2[0].frames_since_update == 0
        assert tracks_frame2[1].frames_since_update == 0
    
    def test_update_increments_frames_since_update_for_unmatched_tracks(self):
        """Verify tracker increments frames_since_update for unmatched tracks."""
        tracker = Tracker()
        
        # Frame 1: Create initial track
        detections_frame1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
        ]
        tracker.update(detections_frame1)
        
        # Frame 2: No detections (track should be unmatched)
        tracks_frame2 = tracker.update([])
        
        # frames_since_update should be incremented
        assert len(tracks_frame2) == 1
        assert tracks_frame2[0].frames_since_update == 1
        assert tracks_frame2[0].is_active == True
    
    def test_update_marks_track_inactive_after_max_frames(self):
        """Verify tracker marks tracks inactive after max_frames_to_skip."""
        tracker = Tracker()
        
        # Create initial track
        detections_frame1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
        ]
        tracker.update(detections_frame1)
        
        # Update with no detections for max_frames_to_skip + 1 frames
        for _ in range(tracker.max_frames_to_skip + 1):
            tracks = tracker.update([])
        
        # Track should be marked inactive
        assert len(tracks) == 1
        assert tracks[0].is_active == False
        assert tracks[0].frames_since_update == tracker.max_frames_to_skip + 1
    
    def test_update_creates_new_track_for_unmatched_detection(self):
        """Verify tracker creates new track for detection that doesn't match existing tracks."""
        tracker = Tracker()
        
        # Frame 1: Create initial track
        detections_frame1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
        ]
        tracker.update(detections_frame1)
        
        # Frame 2: Detection far away (should create new track)
        detections_frame2 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=2),  # Matches existing
            Detection(bbox=(500, 500, 50, 50), confidence=0.8, class_id=1, frame_id=2),  # New track
        ]
        tracks_frame2 = tracker.update(detections_frame2)
        
        # Should have 2 tracks now
        assert len(tracks_frame2) == 2
        assert tracks_frame2[0].track_id == 0  # Original track
        assert tracks_frame2[1].track_id == 1  # New track
    
    def test_update_filters_matches_by_iou_threshold(self):
        """Verify tracker only matches tracks with IoU > threshold."""
        tracker = Tracker()
        
        # Frame 1: Create initial track
        detections_frame1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
        ]
        tracker.update(detections_frame1)
        
        # Frame 2: Detection with low IoU (should not match, create new track)
        # Move detection far enough that IoU < 0.3
        detections_frame2 = [
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=0, frame_id=2),
        ]
        tracks_frame2 = tracker.update(detections_frame2)
        
        # Should have 2 tracks (original unmatched + new track)
        assert len(tracks_frame2) == 2
        assert tracks_frame2[0].frames_since_update == 1  # Original track unmatched
        assert tracks_frame2[1].frames_since_update == 0  # New track


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestTrackUpdateAndManagement:
    """Test track update and management functionality (Task 6.3)."""
    
    def test_matched_track_updates_with_kalman_filter(self):
        """Verify matched tracks are updated with Kalman filter."""
        tracker = Tracker()
        
        # Create initial track
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection1])
        initial_track_id = tracks[0].track_id
        
        # Update with detection at slightly different position
        detection2 = Detection(bbox=(110, 110, 50, 50), confidence=0.85, class_id=0, frame_id=2)
        tracks = tracker.update([detection2])
        
        # Verify track was updated (not new track created)
        assert len(tracks) == 1
        assert tracks[0].track_id == initial_track_id
        
        # Verify frames_since_update was reset
        assert tracks[0].frames_since_update == 0
        
        # Verify bbox was updated
        assert tracks[0].bbox == (110, 110, 50, 50)
        
        # Verify confidence was updated
        assert tracks[0].confidence == 0.85
        
        # Verify track is active
        assert tracks[0].is_active == True
    
    def test_trajectory_history_stores_last_60_positions(self):
        """Verify trajectory history stores last 60 positions (circular buffer)."""
        tracker = Tracker()
        
        # Create initial track
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection1])
        
        # Update with 70 detections (more than max_trajectory_length)
        for i in range(70):
            detection = Detection(bbox=(100 + i, 100 + i, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracks = tracker.update([detection])
        
        # Verify trajectory length is capped at max_trajectory_length (60)
        assert len(tracks[0].trajectory) == tracker.max_trajectory_length
        
        # Verify oldest positions were removed (circular buffer behavior)
        # The trajectory should contain the most recent 60 positions
        first_position = tracks[0].trajectory[0]
        last_position = tracks[0].trajectory[-1]
        
        # First position should be from an earlier frame (older than initial position)
        assert first_position[0] > 100  # Older than initial position
        
        # Last position should be approximately from the most recent frame
        # Allow some tolerance due to Kalman filtering
        expected_last_x = 100 + 70 + 25  # bbox x + offset + half width
        assert abs(last_position[0] - expected_last_x) < 5  # Allow 5 pixel tolerance
    
    def test_velocity_computed_from_moving_average(self):
        """Verify velocity is computed using moving average over last 5 frames."""
        tracker = Tracker()
        
        # Create initial track
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection1])
        
        # Update with detections moving at constant velocity (10 pixels/frame in x and y)
        for i in range(10):
            detection = Detection(bbox=(100 + (i+1)*10, 100 + (i+1)*10, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracks = tracker.update([detection])
        
        # Verify velocity is approximately (10, 10)
        vx, vy = tracks[0].velocity
        # Allow some error due to Kalman filtering and moving average
        assert abs(vx - 10.0) < 2.0
        assert abs(vy - 10.0) < 2.0
    
    def test_unmatched_track_adds_predicted_position_to_trajectory(self):
        """Verify unmatched tracks add predicted position to trajectory."""
        tracker = Tracker()
        
        # Create initial track with some movement
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracker.update([detection1])
        detection2 = Detection(bbox=(110, 110, 50, 50), confidence=0.9, class_id=0, frame_id=2)
        tracker.update([detection2])
        
        initial_trajectory_length = len(tracker.tracks[0].trajectory)
        
        # Update with no detections (track should use prediction)
        tracks = tracker.update([])
        
        # Verify trajectory length increased (predicted position added)
        assert len(tracks[0].trajectory) == initial_trajectory_length + 1
        
        # Verify frames_since_update incremented
        assert tracks[0].frames_since_update == 1
    
    def test_new_tracks_created_with_unique_ids(self):
        """Verify new tracks are created with unique IDs."""
        tracker = Tracker()
        
        # Create multiple tracks
        detections = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
            Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=1)
        ]
        tracks = tracker.update(detections)
        
        # Verify unique IDs
        track_ids = [track.track_id for track in tracks]
        assert len(track_ids) == len(set(track_ids))  # All IDs are unique
        assert track_ids == [0, 1, 2]
    
    def test_compute_velocity_from_trajectory_helper(self):
        """Verify _compute_velocity_from_trajectory helper method."""
        tracker = Tracker()
        
        # Test with empty trajectory
        velocity = tracker._compute_velocity_from_trajectory([])
        assert velocity == (0.0, 0.0)
        
        # Test with single position
        velocity = tracker._compute_velocity_from_trajectory([(100, 100)])
        assert velocity == (0.0, 0.0)
        
        # Test with constant velocity trajectory
        trajectory = [(100, 100), (110, 110), (120, 120), (130, 130), (140, 140)]
        velocity = tracker._compute_velocity_from_trajectory(trajectory)
        assert velocity == (10.0, 10.0)
        
        # Test with varying velocity (should average)
        trajectory = [(100, 100), (110, 105), (120, 115), (130, 120)]
        velocity = tracker._compute_velocity_from_trajectory(trajectory)
        # Average: (10+10+10)/3 = 10, (5+10+5)/3 = 6.67
        assert abs(velocity[0] - 10.0) < 0.1
        assert abs(velocity[1] - 6.67) < 0.1
    
    def test_trajectory_circular_buffer_behavior(self):
        """Verify trajectory acts as circular buffer with max 60 positions."""
        tracker = Tracker()
        
        # Create track and add many positions
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracker.update([detection1])
        
        # Add 100 more detections
        for i in range(100):
            detection = Detection(bbox=(100 + i, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracker.update([detection])
        
        # Verify trajectory length never exceeds max_trajectory_length
        assert len(tracker.tracks[0].trajectory) == tracker.max_trajectory_length
        assert len(tracker.tracks[0].trajectory) == 60
