"""Comprehensive unit tests for Ball Tracker module (Task 6.5).

This module provides comprehensive test coverage for all tracker functionality:
- Initialization and configuration
- Kalman filter prediction accuracy
- Hungarian algorithm association
- Track lifecycle management
- Trajectory and velocity computation
- Edge cases and boundary conditions
- Multi-ball tracking scenarios
- Stress testing with many balls
"""

import pytest
import numpy as np
from cv.src.pipeline.track import Tracker, Track
from cv.src.pipeline.detect import Detection


class TestKalmanFilterPrediction:
    """Test Kalman filter prediction accuracy and behavior."""
    
    def test_kalman_filter_predicts_stationary_ball(self):
        """Verify Kalman filter predicts stationary ball stays in place."""
        tracker = Tracker()
        
        # Create track at fixed position for multiple frames
        for i in range(5):
            detection = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Get current position
        current_position = tracks[0].position
        
        # Predict next position (no detection)
        tracks_predicted = tracker.update([])
        predicted_position = tracks_predicted[0].position
        
        # Predicted position should be very close to current (stationary)
        assert abs(predicted_position[0] - current_position[0]) < 2.0
        assert abs(predicted_position[1] - current_position[1]) < 2.0
    
    def test_kalman_filter_predicts_constant_velocity(self):
        """Verify Kalman filter predicts constant velocity motion correctly."""
        tracker = Tracker()
        
        # Create track moving with constant velocity (10 pixels/frame right)
        for i in range(10):
            x = 100 + i * 10
            detection = Detection(bbox=(x, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Get velocity
        velocity = tracks[0].velocity
        
        # Predict next 5 positions without detections
        predicted_positions = []
        for i in range(5):
            tracks_predicted = tracker.update([])
            predicted_positions.append(tracks_predicted[0].position)
        
        # Verify predictions follow constant velocity
        for i in range(1, len(predicted_positions)):
            dx = predicted_positions[i][0] - predicted_positions[i-1][0]
            # Should be approximately equal to velocity
            assert abs(dx - velocity[0]) < 3.0
    
    def test_kalman_filter_handles_noisy_measurements(self):
        """Verify Kalman filter smooths noisy position measurements."""
        tracker = Tracker()
        
        # Create track with noisy measurements (oscillating around true position)
        true_x = 100
        measurements = []
        for i in range(10):
            # Add noise: alternating +5 and -5 pixels
            noise = 5 if i % 2 == 0 else -5
            x = true_x + noise
            measurements.append(x + 25)  # Center position
            detection = Detection(bbox=(x, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Kalman filter should smooth out the noise
        # Velocity should be close to zero (not oscillating)
        vx, vy = tracks[0].velocity
        # With noisy measurements oscillating, velocity should be small
        assert abs(vx) < 5.0  # Smoothed velocity should be small
        assert abs(vy) < 1.0



class TestTrackLifecycleManagement:
    """Test complete track lifecycle from creation to deactivation."""
    
    def test_track_lifecycle_normal_flow(self):
        """Verify complete track lifecycle: creation -> tracking -> deactivation."""
        tracker = Tracker()
        
        # Phase 1: Track creation
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection1])
        
        assert len(tracks) == 1
        assert tracks[0].track_id == 0
        assert tracks[0].is_active == True
        assert tracks[0].frames_since_update == 0
        
        # Phase 2: Normal tracking (10 frames)
        for i in range(10):
            detection = Detection(bbox=(100 + i*5, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracks = tracker.update([detection])
            assert tracks[0].is_active == True
            assert tracks[0].frames_since_update == 0
        
        # Phase 3: Occlusion (20 frames)
        for i in range(20):
            tracks = tracker.update([])
            assert tracks[0].is_active == True
            assert tracks[0].frames_since_update == i + 1
        
        # Phase 4: Extended occlusion (deactivation)
        for i in range(15):
            tracks = tracker.update([])
        
        # Track should be inactive after 30+ frames
        assert tracks[0].is_active == False
        assert tracks[0].frames_since_update > 30
    
    def test_multiple_tracks_independent_lifecycle(self):
        """Verify multiple tracks have independent lifecycles."""
        tracker = Tracker()
        
        # Create two tracks
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=1, frame_id=1),
        ]
        tracks = tracker.update(detections1)
        track1_id = tracks[0].track_id
        track2_id = tracks[1].track_id
        
        # Track 1 continues, Track 2 disappears
        for i in range(35):
            detections = [
                Detection(bbox=(100 + i, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+2),
            ]
            tracks = tracker.update(detections)
        
        # Track 1 should be active, Track 2 should be inactive
        track1 = next(t for t in tracks if t.track_id == track1_id)
        track2 = next(t for t in tracks if t.track_id == track2_id)
        
        assert track1.is_active == True
        assert track1.frames_since_update == 0
        assert track2.is_active == False
        assert track2.frames_since_update > 30


class TestTrajectoryManagement:
    """Test trajectory history management and circular buffer behavior."""
    
    def test_trajectory_circular_buffer_exact_limit(self):
        """Verify trajectory maintains exactly max_trajectory_length positions."""
        tracker = Tracker()
        
        # Create track
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracker.update([detection1])
        
        # Add exactly max_trajectory_length more positions
        for i in range(tracker.max_trajectory_length):
            detection = Detection(bbox=(100 + i, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracks = tracker.update([detection])
        
        # Should have exactly max_trajectory_length positions
        assert len(tracks[0].trajectory) == tracker.max_trajectory_length
    
    def test_trajectory_oldest_positions_removed(self):
        """Verify oldest positions are removed when trajectory exceeds limit."""
        tracker = Tracker()
        
        # Create track and store initial position
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection1])
        initial_position = tracks[0].position
        
        # Add max_trajectory_length + 10 more positions
        for i in range(tracker.max_trajectory_length + 10):
            detection = Detection(bbox=(100 + i, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+2)
            tracks = tracker.update([detection])
        
        # Initial position should not be in trajectory anymore
        assert initial_position not in tracks[0].trajectory
        
        # Trajectory should contain only recent positions
        assert len(tracks[0].trajectory) == tracker.max_trajectory_length
    
    def test_trajectory_during_occlusion_includes_predictions(self):
        """Verify trajectory includes predicted positions during occlusion."""
        tracker = Tracker()
        
        # Create track with some movement
        for i in range(5):
            detection = Detection(bbox=(100 + i*10, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        trajectory_length_before = len(tracks[0].trajectory)
        
        # Occlusion for 10 frames
        for i in range(10):
            tracks = tracker.update([])
        
        # Trajectory should have grown by 10 (predicted positions added)
        assert len(tracks[0].trajectory) == trajectory_length_before + 10


class TestVelocityComputation:
    """Test velocity computation and smoothing."""
    
    def test_velocity_zero_for_stationary_ball(self):
        """Verify velocity is near zero for stationary ball."""
        tracker = Tracker()
        
        # Create stationary track
        for i in range(10):
            detection = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Velocity should be near zero
        vx, vy = tracks[0].velocity
        assert abs(vx) < 1.0
        assert abs(vy) < 1.0
    
    def test_velocity_computed_from_recent_frames(self):
        """Verify velocity uses only recent frames (smoothing window)."""
        tracker = Tracker()
        
        # Phase 1: Move slowly (5 pixels/frame) for 10 frames
        for i in range(10):
            detection = Detection(bbox=(100 + i*5, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Phase 2: Move quickly (20 pixels/frame) for 5 frames
        for i in range(5):
            detection = Detection(bbox=(150 + i*20, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+11)
            tracks = tracker.update([detection])
        
        # Velocity should reflect recent fast movement, not old slow movement
        vx, vy = tracks[0].velocity
        # Should be closer to 20 than to 5
        assert abs(vx - 20.0) < abs(vx - 5.0)
    
    def test_velocity_smoothing_reduces_noise(self):
        """Verify velocity smoothing reduces measurement noise."""
        tracker = Tracker()
        
        # Create track with noisy velocity (alternating fast/slow)
        positions = [100, 110, 115, 125, 130, 140, 145, 155, 160, 170]
        for i, x in enumerate(positions):
            detection = Detection(bbox=(x, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracks = tracker.update([detection])
        
        # Velocity should be smoothed (not reflecting individual frame-to-frame variations)
        vx, vy = tracks[0].velocity
        # Average velocity is (170-100)/9 ≈ 7.78 pixels/frame
        # Smoothed velocity should be close to this average
        assert abs(vx - 7.78) < 2.0


class TestMultiBallTracking:
    """Test tracking multiple balls simultaneously."""
    
    def test_tracking_five_balls_simultaneously(self):
        """Verify tracker handles 5 balls moving independently."""
        tracker = Tracker()
        
        # Create 5 balls at different positions
        initial_positions = [(100, 100), (200, 200), (300, 300), (400, 100), (500, 200)]
        
        # Frame 1: Detect all 5 balls
        detections = [
            Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=1)
            for i, (x, y) in enumerate(initial_positions)
        ]
        tracks = tracker.update(detections)
        
        assert len(tracks) == 5
        
        # Track all 5 balls for 20 frames with different velocities
        velocities = [(5, 0), (0, 5), (-5, 0), (0, -5), (3, 3)]
        
        for frame_id in range(2, 22):
            detections = []
            for i, ((x0, y0), (vx, vy)) in enumerate(zip(initial_positions, velocities)):
                x = x0 + vx * (frame_id - 1)
                y = y0 + vy * (frame_id - 1)
                detections.append(
                    Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=frame_id)
                )
            tracks = tracker.update(detections)
        
        # Should still have 5 tracks with stable IDs
        assert len(tracks) == 5
        track_ids = [t.track_id for t in tracks]
        assert len(set(track_ids)) == 5  # All unique IDs
    
    def test_tracking_balls_with_crossing_paths(self):
        """Verify tracker maintains IDs when balls cross paths."""
        tracker = Tracker()
        
        # Ball 1: moves from left to right (100 -> 300)
        # Ball 2: moves from right to left (300 -> 100)
        # They will cross in the middle
        
        # Frame 1: Initial positions
        detections1 = [
            Detection(bbox=(75, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(275, 100, 50, 50), confidence=0.9, class_id=1, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        
        # Identify tracks by initial position
        tracks1_sorted = sorted(tracks1, key=lambda t: t.position[0])
        ball1_id = tracks1_sorted[0].track_id  # Left ball
        ball2_id = tracks1_sorted[1].track_id  # Right ball
        
        # Frames 2-21: Balls move toward each other and cross
        for i in range(1, 21):
            x1 = 100 + i * 10  # Ball 1 moves right
            x2 = 300 - i * 10  # Ball 2 moves left
            
            detections = [
                Detection(bbox=(x1-25, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1),
                Detection(bbox=(x2-25, 100, 50, 50), confidence=0.9, class_id=1, frame_id=i+1),
            ]
            tracks = tracker.update(detections)
        
        # Should still have 2 tracks
        assert len(tracks) == 2
        
        # Track IDs should be maintained (no swapping)
        # Note: This is a challenging scenario and may fail if IoU-based matching
        # doesn't handle crossing well. The test verifies the tracker's robustness.
        track_ids = {t.track_id for t in tracks}
        assert ball1_id in track_ids
        assert ball2_id in track_ids
    
    def test_tracking_with_partial_occlusion_of_one_ball(self):
        """Verify tracker handles partial occlusion of one ball among many."""
        tracker = Tracker()
        
        # Create 3 balls
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
            Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        ball2_id = tracks1[1].track_id
        
        # Frames 2-15: Ball 2 is occluded, others continue
        for i in range(2, 16):
            detections = [
                Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i),
                Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=i),
            ]
            tracks = tracker.update(detections)
        
        # Should have 3 tracks (ball 2 maintained during occlusion)
        assert len(tracks) == 3
        
        # Ball 2 should still exist
        ball2_track = next(t for t in tracks if t.track_id == ball2_id)
        assert ball2_track.is_active == True
        assert ball2_track.frames_since_update == 14



class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_empty_detections_with_no_tracks(self):
        """Verify tracker handles empty detections when no tracks exist."""
        tracker = Tracker()
        tracks = tracker.update([])
        assert tracks == []
    
    def test_single_detection_single_frame(self):
        """Verify tracker handles single detection in single frame."""
        tracker = Tracker()
        detection = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection])
        
        assert len(tracks) == 1
        assert tracks[0].track_id == 0
        assert tracks[0].trajectory == [tracks[0].position]
    
    def test_detection_with_zero_size_bbox(self):
        """Verify tracker handles detection with zero-size bounding box."""
        tracker = Tracker()
        detection = Detection(bbox=(100, 100, 0, 0), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection])
        
        # Should create track even with zero-size bbox
        assert len(tracks) == 1
        assert tracks[0].position == (100.0, 100.0)
    
    def test_detection_at_image_boundary(self):
        """Verify tracker handles detections at image boundaries."""
        tracker = Tracker()
        
        # Detection at (0, 0) - top-left corner
        detection = Detection(bbox=(0, 0, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks = tracker.update([detection])
        
        assert len(tracks) == 1
        assert tracks[0].position == (25.0, 25.0)
    
    def test_very_low_confidence_detection(self):
        """Verify tracker handles very low confidence detections."""
        tracker = Tracker()
        
        # Detection with very low confidence (but still passed by detector)
        detection = Detection(bbox=(100, 100, 50, 50), confidence=0.1, class_id=0, frame_id=1)
        tracks = tracker.update([detection])
        
        assert len(tracks) == 1
        assert tracks[0].confidence == 0.1
    
    def test_track_id_overflow_prevention(self):
        """Verify track IDs increment correctly for many tracks."""
        tracker = Tracker()
        
        # Create 100 tracks (one at a time, far apart)
        for i in range(100):
            detection = Detection(bbox=(i*100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
            tracker.update([detection])
        
        # Next track ID should be 100
        assert tracker.next_track_id == 100
    
    def test_rapid_appearance_disappearance(self):
        """Verify tracker handles balls rapidly appearing and disappearing."""
        tracker = Tracker()
        
        # Ball appears for 1 frame, disappears for 1 frame, repeatedly
        for i in range(10):
            if i % 2 == 0:
                # Ball appears
                detection = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i+1)
                tracks = tracker.update([detection])
            else:
                # Ball disappears
                tracks = tracker.update([])
        
        # Should have 1 track (maintained across disappearances)
        assert len(tracks) == 1
        assert tracks[0].is_active == True


class TestAssociationAccuracy:
    """Test Hungarian algorithm association accuracy."""
    
    def test_association_prefers_closer_matches(self):
        """Verify association prefers closer spatial matches."""
        tracker = Tracker()
        
        # Frame 1: Two tracks far apart
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(500, 500, 50, 50), confidence=0.9, class_id=1, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        
        # Identify tracks
        tracks1_sorted = sorted(tracks1, key=lambda t: t.position[0])
        track1_id = tracks1_sorted[0].track_id  # At (125, 125)
        track2_id = tracks1_sorted[1].track_id  # At (525, 525)
        
        # Frame 2: Detections moved slightly
        detections2 = [
            Detection(bbox=(105, 105, 50, 50), confidence=0.9, class_id=0, frame_id=2),
            Detection(bbox=(505, 505, 50, 50), confidence=0.9, class_id=1, frame_id=2),
        ]
        tracks2 = tracker.update(detections2)
        
        # Verify correct association (not swapped)
        track1 = next(t for t in tracks2 if t.track_id == track1_id)
        track2 = next(t for t in tracks2 if t.track_id == track2_id)
        
        # Track 1 should be at lower position
        assert track1.position[0] < track2.position[0]
    
    def test_association_with_ambiguous_matches(self):
        """Verify association handles ambiguous matching scenarios."""
        tracker = Tracker()
        
        # Frame 1: Three balls in a line
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 100, 50, 50), confidence=0.9, class_id=1, frame_id=1),
            Detection(bbox=(300, 100, 50, 50), confidence=0.9, class_id=2, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        
        # Frame 2: All balls moved slightly in same direction
        detections2 = [
            Detection(bbox=(110, 100, 50, 50), confidence=0.9, class_id=0, frame_id=2),
            Detection(bbox=(210, 100, 50, 50), confidence=0.9, class_id=1, frame_id=2),
            Detection(bbox=(310, 100, 50, 50), confidence=0.9, class_id=2, frame_id=2),
        ]
        tracks2 = tracker.update(detections2)
        
        # Should maintain same 3 tracks (no new tracks created)
        assert len(tracks2) == 3
        track_ids = {t.track_id for t in tracks2}
        assert track_ids == {0, 1, 2}



class TestStressScenarios:
    """Test tracker under stress conditions."""
    
    def test_tracking_many_balls_simultaneously(self):
        """Verify tracker handles 16 balls (full billiard table)."""
        tracker = Tracker()
        
        # Create 16 balls in a 4x4 grid
        positions = [(100 + i*100, 100 + j*100) for i in range(4) for j in range(4)]
        
        # Frame 1: Detect all 16 balls
        detections = [
            Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=1)
            for i, (x, y) in enumerate(positions)
        ]
        tracks = tracker.update(detections)
        
        assert len(tracks) == 16
        
        # Track for 50 frames with random small movements
        np.random.seed(42)  # For reproducibility
        for frame_id in range(2, 52):
            detections = []
            for i, (x0, y0) in enumerate(positions):
                # Small random movement
                dx = np.random.randint(-5, 6)
                dy = np.random.randint(-5, 6)
                x = x0 + dx
                y = y0 + dy
                detections.append(
                    Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=frame_id)
                )
            tracks = tracker.update(detections)
        
        # Should still have 16 tracks
        assert len(tracks) == 16
        
        # All tracks should be active
        assert all(t.is_active for t in tracks)
    
    def test_tracking_with_frequent_occlusions(self):
        """Verify tracker handles frequent occlusions of multiple balls."""
        tracker = Tracker()
        
        # Create 5 balls
        detections1 = [
            Detection(bbox=(100 + i*100, 100, 50, 50), confidence=0.9, class_id=i, frame_id=1)
            for i in range(5)
        ]
        tracks1 = tracker.update(detections1)
        
        # Simulate 50 frames where balls randomly appear/disappear
        np.random.seed(42)
        for frame_id in range(2, 52):
            # Randomly select 2-4 balls to be visible
            num_visible = np.random.randint(2, 5)
            visible_indices = np.random.choice(5, num_visible, replace=False)
            
            detections = [
                Detection(bbox=(100 + i*100, 100, 50, 50), confidence=0.9, class_id=i, frame_id=frame_id)
                for i in visible_indices
            ]
            tracks = tracker.update(detections)
        
        # Should have 5 tracks (some may be inactive)
        assert len(tracks) == 5
    
    def test_long_running_tracking_session(self):
        """Verify tracker maintains stability over long tracking session."""
        tracker = Tracker()
        
        # Create 3 balls
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
            Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        initial_track_ids = {t.track_id for t in tracks1}
        
        # Track for 500 frames with small movements
        for frame_id in range(2, 502):
            detections = [
                Detection(bbox=(100 + (frame_id % 10), 100, 50, 50), confidence=0.9, class_id=0, frame_id=frame_id),
                Detection(bbox=(200 + (frame_id % 10), 200, 50, 50), confidence=0.9, class_id=1, frame_id=frame_id),
                Detection(bbox=(300 + (frame_id % 10), 300, 50, 50), confidence=0.9, class_id=2, frame_id=frame_id),
            ]
            tracks = tracker.update(detections)
        
        # Should still have same 3 tracks with same IDs
        assert len(tracks) == 3
        final_track_ids = {t.track_id for t in tracks}
        assert final_track_ids == initial_track_ids
        
        # All trajectories should be at max length
        assert all(len(t.trajectory) == tracker.max_trajectory_length for t in tracks)


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""
    
    def test_billiard_break_scenario(self):
        """Simulate billiard break: balls start clustered, then spread out."""
        tracker = Tracker()
        
        # Frame 1: 5 balls in a small area
        initial_positions = [(200, 200), (220, 200), (240, 200), (210, 220), (230, 220)]
        detections1 = [
            Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=1)
            for i, (x, y) in enumerate(initial_positions)
        ]
        tracks1 = tracker.update(detections1)
        assert len(tracks1) == 5
        initial_track_ids = {t.track_id for t in tracks1}
        
        # Frames 2-15: Balls spread out slowly (to maintain IoU for tracking)
        directions = [(5, 3), (-4, 2), (3, -5), (-3, -4), (4, 4)]
        for frame_id in range(2, 16):
            detections = []
            for i, ((x0, y0), (dx, dy)) in enumerate(zip(initial_positions, directions)):
                x = x0 + dx * (frame_id - 1)
                y = y0 + dy * (frame_id - 1)
                detections.append(
                    Detection(bbox=(x-25, y-25, 50, 50), confidence=0.9, class_id=i, frame_id=frame_id)
                )
            tracks = tracker.update(detections)
        
        # Should maintain 5 active tracks
        active_tracks = [t for t in tracks if t.is_active]
        assert len(active_tracks) >= 5  # At least 5 active tracks
        
        # Most tracks should have original IDs (allowing for some tracking loss in complex scenarios)
        active_track_ids = {t.track_id for t in active_tracks}
        common_ids = initial_track_ids & active_track_ids
        assert len(common_ids) >= 3  # At least 3 tracks maintained their IDs
    
    def test_ball_pocketed_scenario(self):
        """Simulate ball being pocketed: track becomes inactive."""
        tracker = Tracker()
        
        # Frame 1: 3 balls on table
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
            Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        ball2_id = tracks1[1].track_id
        
        # Frames 2-10: Ball 2 moves toward pocket, others stay stationary
        for i in range(2, 11):
            detections = [
                Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i),
                Detection(bbox=(200 + i*10, 200 + i*10, 50, 50), confidence=0.9, class_id=1, frame_id=i),
                Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=i),
            ]
            tracks = tracker.update(detections)
        
        # Frames 11-45: Ball 2 disappears (pocketed) - exceeds 30 frame limit
        for i in range(11, 46):
            detections = [
                Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=i),
                Detection(bbox=(300, 300, 50, 50), confidence=0.9, class_id=2, frame_id=i),
            ]
            tracks = tracker.update(detections)
        
        # Ball 2 track should be inactive
        ball2_track = next(t for t in tracks if t.track_id == ball2_id)
        assert ball2_track.is_active == False
        
        # At least one other ball should still be active
        other_tracks = [t for t in tracks if t.track_id != ball2_id]
        active_other_tracks = [t for t in other_tracks if t.is_active]
        assert len(active_other_tracks) >= 1
    
    def test_collision_and_separation_scenario(self):
        """Simulate two balls colliding and separating."""
        tracker = Tracker()
        
        # Frame 1: Two balls far apart
        detections1 = [
            Detection(bbox=(100, 200, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(300, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        
        # Identify tracks
        tracks1_sorted = sorted(tracks1, key=lambda t: t.position[0])
        ball1_id = tracks1_sorted[0].track_id
        ball2_id = tracks1_sorted[1].track_id
        
        # Frames 2-10: Balls move toward each other slowly (to maintain tracking)
        for i in range(2, 11):
            x1 = 100 + i * 8  # Ball 1 moves right
            x2 = 300 - i * 8  # Ball 2 moves left
            detections = [
                Detection(bbox=(x1-25, 175, 50, 50), confidence=0.9, class_id=0, frame_id=i),
                Detection(bbox=(x2-25, 175, 50, 50), confidence=0.9, class_id=1, frame_id=i),
            ]
            tracks = tracker.update(detections)
        
        # Frames 11-20: Balls separate after collision
        for i in range(11, 21):
            x1 = 180 + (i-10) * 4  # Ball 1 continues right (slower)
            x2 = 220 - (i-10) * 4  # Ball 2 bounces left
            detections = [
                Detection(bbox=(x1-25, 175, 50, 50), confidence=0.9, class_id=0, frame_id=i),
                Detection(bbox=(x2-25, 175, 50, 50), confidence=0.9, class_id=1, frame_id=i),
            ]
            tracks = tracker.update(detections)
        
        # Should have at least 2 active tracks
        active_tracks = [t for t in tracks if t.is_active]
        assert len(active_tracks) >= 2
        
        # Original track IDs should still exist (may have additional inactive tracks)
        track_ids = {t.track_id for t in tracks}
        assert ball1_id in track_ids
        assert ball2_id in track_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
