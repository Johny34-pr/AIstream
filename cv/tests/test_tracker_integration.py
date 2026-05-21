"""Integration tests for tracker prediction and association."""

import pytest
import numpy as np
from cv.src.pipeline.track import Tracker
from cv.src.pipeline.detect import Detection


class TestTrackerPredictionAndAssociation:
    """Test tracker prediction and association functionality."""
    
    def test_prediction_and_association_with_moving_ball(self):
        """Verify tracker predicts and associates a moving ball correctly."""
        tracker = Tracker()
        
        # Simulate a ball moving from left to right
        positions = [
            (100, 100),  # Frame 1
            (110, 100),  # Frame 2 - moved 10 pixels right
            (120, 100),  # Frame 3 - moved 10 pixels right
            (130, 100),  # Frame 4 - moved 10 pixels right
        ]
        
        track_ids = []
        
        for frame_id, (x, y) in enumerate(positions, start=1):
            # Create detection at current position
            detection = Detection(
                bbox=(x - 25, y - 25, 50, 50),  # Center at (x, y)
                confidence=0.9,
                class_id=0,
                frame_id=frame_id
            )
            
            # Update tracker
            tracks = tracker.update([detection])
            
            # Should have exactly one track
            assert len(tracks) == 1
            
            # Track ID should remain consistent
            track_ids.append(tracks[0].track_id)
        
        # All track IDs should be the same (stable tracking)
        assert all(tid == track_ids[0] for tid in track_ids), \
            f"Track IDs not stable: {track_ids}"
    
    def test_prediction_and_association_with_multiple_balls(self):
        """Verify tracker handles multiple balls moving independently."""
        tracker = Tracker()
        
        # Simulate two balls moving in different directions
        ball1_positions = [(100, 100), (110, 100), (120, 100)]  # Moving right
        ball2_positions = [(200, 200), (200, 210), (200, 220)]  # Moving down
        
        ball1_track_ids = []
        ball2_track_ids = []
        
        for frame_id in range(1, 4):
            x1, y1 = ball1_positions[frame_id - 1]
            x2, y2 = ball2_positions[frame_id - 1]
            
            detections = [
                Detection(
                    bbox=(x1 - 25, y1 - 25, 50, 50),
                    confidence=0.9,
                    class_id=0,
                    frame_id=frame_id
                ),
                Detection(
                    bbox=(x2 - 25, y2 - 25, 50, 50),
                    confidence=0.9,
                    class_id=1,
                    frame_id=frame_id
                ),
            ]
            
            tracks = tracker.update(detections)
            
            # Should have exactly two tracks
            assert len(tracks) == 2
            
            # Sort tracks by position to identify which is which
            tracks_sorted = sorted(tracks, key=lambda t: t.position[0])
            
            ball1_track_ids.append(tracks_sorted[0].track_id)
            ball2_track_ids.append(tracks_sorted[1].track_id)
        
        # Each ball should maintain its own stable track ID
        assert all(tid == ball1_track_ids[0] for tid in ball1_track_ids), \
            f"Ball 1 track IDs not stable: {ball1_track_ids}"
        assert all(tid == ball2_track_ids[0] for tid in ball2_track_ids), \
            f"Ball 2 track IDs not stable: {ball2_track_ids}"
        
        # The two balls should have different track IDs
        assert ball1_track_ids[0] != ball2_track_ids[0], \
            "Both balls have the same track ID"
    
    def test_prediction_maintains_track_during_missed_detection(self):
        """Verify tracker maintains track using prediction when detection is missed."""
        tracker = Tracker()
        
        # Frame 1: Detect ball
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks1 = tracker.update([detection1])
        original_track_id = tracks1[0].track_id
        
        # Frame 2: No detection (simulating missed detection)
        tracks2 = tracker.update([])
        
        # Track should still exist
        assert len(tracks2) == 1
        assert tracks2[0].track_id == original_track_id
        assert tracks2[0].is_active == True
        assert tracks2[0].frames_since_update == 1
        
        # Frame 3: Ball reappears nearby
        detection3 = Detection(bbox=(105, 105, 50, 50), confidence=0.9, class_id=0, frame_id=3)
        tracks3 = tracker.update([detection3])
        
        # Should match to the same track
        assert len(tracks3) == 1
        assert tracks3[0].track_id == original_track_id
        assert tracks3[0].frames_since_update == 0
    
    def test_hungarian_algorithm_optimal_assignment(self):
        """Verify Hungarian algorithm finds optimal track-detection assignment."""
        tracker = Tracker()
        
        # Frame 1: Create two tracks
        detections1 = [
            Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1),
            Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=1, frame_id=1),
        ]
        tracks1 = tracker.update(detections1)
        
        # Sort tracks by position to identify them consistently
        tracks1_sorted = sorted(tracks1, key=lambda t: t.position[0])
        track_id_at_100 = tracks1_sorted[0].track_id  # Track at lower x position
        track_id_at_200 = tracks1_sorted[1].track_id  # Track at higher x position
        
        # Frame 2: Detections in swapped order (but still close to original positions)
        # This tests that Hungarian algorithm correctly matches based on IoU, not order
        detections2 = [
            Detection(bbox=(205, 205, 50, 50), confidence=0.9, class_id=1, frame_id=2),  # Near (200, 200)
            Detection(bbox=(105, 105, 50, 50), confidence=0.9, class_id=0, frame_id=2),  # Near (100, 100)
        ]
        tracks2 = tracker.update(detections2)
        
        # Should still have two tracks with same IDs
        assert len(tracks2) == 2
        
        # Sort tracks by position to identify them
        tracks2_sorted = sorted(tracks2, key=lambda t: t.position[0])
        
        # Track IDs should match original positions (optimal assignment)
        # The track at lower x should still have the original ID from position ~100
        # The track at higher x should still have the original ID from position ~200
        assert tracks2_sorted[0].track_id == track_id_at_100, \
            f"Track at lower x has ID {tracks2_sorted[0].track_id}, expected {track_id_at_100}"
        assert tracks2_sorted[1].track_id == track_id_at_200, \
            f"Track at higher x has ID {tracks2_sorted[1].track_id}, expected {track_id_at_200}"
    
    def test_iou_threshold_filtering(self):
        """Verify tracks are only matched when IoU > threshold."""
        tracker = Tracker()
        
        # Frame 1: Create track
        detection1 = Detection(bbox=(100, 100, 50, 50), confidence=0.9, class_id=0, frame_id=1)
        tracks1 = tracker.update([detection1])
        original_track_id = tracks1[0].track_id
        
        # Frame 2: Detection very far away (IoU will be 0)
        detection2 = Detection(bbox=(500, 500, 50, 50), confidence=0.9, class_id=0, frame_id=2)
        tracks2 = tracker.update([detection2])
        
        # Should have two tracks now (original unmatched + new track)
        assert len(tracks2) == 2
        
        # Original track should have frames_since_update incremented
        original_track = next(t for t in tracks2 if t.track_id == original_track_id)
        assert original_track.frames_since_update == 1
        
        # New track should be created
        new_track = next(t for t in tracks2 if t.track_id != original_track_id)
        assert new_track.frames_since_update == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
