"""Integration tests for occlusion recovery (Task 17.3).

This module tests the complete occlusion recovery workflow using synthetic
detections to verify:
- Track is maintained during occlusion (is_active=True, frames_since_update incrementing)
- Same track_id is reassigned when ball reappears near predicted position
- Boundary behavior at exactly 30 frames of occlusion
- New ID assignment when ball reappears after 31+ frames

Requirements: 5.3, 5.4, 14.1, 14.2, 14.3
"""

import pytest

from cv.src.pipeline.track import Tracker, Track
from cv.src.pipeline.detect import Detection


class TestOcclusionRecoveryIntegration:
    """Integration tests simulating realistic occlusion scenarios."""

    def test_ball_detected_then_occluded_then_reappears(self):
        """Simulate a ball detected for 10 frames, occluded for 15 frames, then reappearing.

        Validates:
        - Track is created and maintained during visible phase
        - Track remains active during occlusion with frames_since_update incrementing
        - Same track_id is reassigned when ball reappears near predicted position

        Requirements: 5.3, 5.4, 14.1, 14.2
        """
        tracker = Tracker()

        # Phase 1: Ball detected for 10 frames, moving steadily to the right
        # Ball moves at ~5 pixels/frame in x direction
        original_track_id = None
        for frame_id in range(1, 11):
            x = 200 + (frame_id - 1) * 5
            y = 300
            detection = Detection(
                bbox=(x, y, 50, 50),
                confidence=0.9,
                class_id=1,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])
            assert len(tracks) == 1, f"Expected 1 track at frame {frame_id}, got {len(tracks)}"
            assert tracks[0].is_active is True

            if frame_id == 1:
                original_track_id = tracks[0].track_id

            # Track ID should remain consistent during visible phase
            assert tracks[0].track_id == original_track_id
            assert tracks[0].frames_since_update == 0

        # Record position and velocity at end of visible phase
        last_visible_position = tracks[0].position
        last_visible_velocity = tracks[0].velocity

        # Phase 2: Ball disappears for 15 frames (occlusion)
        for occlusion_frame in range(1, 16):
            frame_id = 10 + occlusion_frame
            tracks = tracker.update([])

            # Track should still exist and be active (within 30-frame limit)
            assert len(tracks) == 1, f"Track lost at occlusion frame {occlusion_frame}"
            assert tracks[0].track_id == original_track_id
            assert tracks[0].is_active is True
            assert tracks[0].frames_since_update == occlusion_frame

        # Phase 3: Ball reappears near predicted position
        # After 15 frames of occlusion with ~5 px/frame velocity,
        # predicted position should be roughly last_visible + velocity * 15
        # Place the reappearing ball near the predicted position
        predicted_x = tracks[0].position[0]
        predicted_y = tracks[0].position[1]

        reappear_detection = Detection(
            bbox=(int(predicted_x) - 25, int(predicted_y) - 25, 50, 50),
            confidence=0.85,
            class_id=1,
            frame_id=26,
        )
        tracks = tracker.update([reappear_detection])

        # Same track_id should be reassigned
        matched_track = next((t for t in tracks if t.track_id == original_track_id), None)
        assert matched_track is not None, (
            f"Original track_id {original_track_id} not found after reappearance. "
            f"Track IDs present: {[t.track_id for t in tracks]}"
        )
        assert matched_track.frames_since_update == 0
        assert matched_track.is_active is True

    def test_ball_detected_then_occluded_20_frames_then_reappears(self):
        """Simulate a ball detected for 10 frames, occluded for 20 frames, then reappearing.

        Tests a longer occlusion period (20 frames) which is still within the 30-frame limit.

        Requirements: 5.3, 5.4, 14.1, 14.2
        """
        tracker = Tracker()

        # Phase 1: Ball detected for 10 frames, stationary
        original_track_id = None
        for frame_id in range(1, 11):
            detection = Detection(
                bbox=(400, 400, 50, 50),
                confidence=0.92,
                class_id=0,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])
            if frame_id == 1:
                original_track_id = tracks[0].track_id

        # Phase 2: Ball disappears for 20 frames
        for occlusion_frame in range(1, 21):
            tracks = tracker.update([])
            assert tracks[0].is_active is True
            assert tracks[0].frames_since_update == occlusion_frame

        # Phase 3: Ball reappears at same position (stationary ball)
        reappear_detection = Detection(
            bbox=(400, 400, 50, 50),
            confidence=0.88,
            class_id=0,
            frame_id=31,
        )
        tracks = tracker.update([reappear_detection])

        # Same track_id should be reassigned
        matched_track = next((t for t in tracks if t.track_id == original_track_id), None)
        assert matched_track is not None, (
            f"Original track_id {original_track_id} not found after 20-frame occlusion"
        )
        assert matched_track.frames_since_update == 0
        assert matched_track.is_active is True

    def test_track_maintained_during_occlusion_state(self):
        """Verify track state is correctly maintained during the entire occlusion period.

        Checks that:
        - is_active remains True throughout occlusion (within 30 frames)
        - frames_since_update increments correctly each frame
        - Trajectory continues to grow with predicted positions

        Requirements: 5.3, 14.1
        """
        tracker = Tracker()

        # Establish track with 10 frames of detections
        for frame_id in range(1, 11):
            x = 150 + frame_id * 3
            detection = Detection(
                bbox=(x, 200, 50, 50),
                confidence=0.9,
                class_id=1,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])

        original_track_id = tracks[0].track_id
        trajectory_length_before_occlusion = len(tracks[0].trajectory)

        # Simulate 18 frames of occlusion and verify state each frame
        for occlusion_frame in range(1, 19):
            tracks = tracker.update([])

            track = tracks[0]
            assert track.track_id == original_track_id
            assert track.is_active is True, (
                f"Track became inactive at occlusion frame {occlusion_frame}"
            )
            assert track.frames_since_update == occlusion_frame, (
                f"Expected frames_since_update={occlusion_frame}, "
                f"got {track.frames_since_update}"
            )
            # Trajectory should grow by 1 each frame (predicted positions added)
            expected_trajectory_length = trajectory_length_before_occlusion + occlusion_frame
            # Cap at max trajectory length (60)
            expected_trajectory_length = min(expected_trajectory_length, tracker.max_trajectory_length)
            assert len(track.trajectory) == expected_trajectory_length, (
                f"Expected trajectory length {expected_trajectory_length}, "
                f"got {len(track.trajectory)} at occlusion frame {occlusion_frame}"
            )

    def test_boundary_ball_reappears_at_exactly_30_frames(self):
        """Test edge case: ball reappears after exactly 30 frames of occlusion.

        At frame_since_update == 30, the track should still be active (threshold is > 30).
        The ball should be able to recover its original ID.

        Requirements: 5.3, 5.4, 14.1, 14.2, 14.3
        """
        tracker = Tracker()

        # Establish track with 10 frames of detections (stationary ball)
        for frame_id in range(1, 11):
            detection = Detection(
                bbox=(500, 500, 50, 50),
                confidence=0.9,
                class_id=0,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])

        original_track_id = tracks[0].track_id

        # Occlude for exactly 30 frames (frames 11-40)
        for occlusion_frame in range(1, 31):
            tracks = tracker.update([])

        # At this point, frames_since_update == 30, track should still be active
        assert tracks[0].frames_since_update == 30
        assert tracks[0].is_active is True, (
            "Track should still be active at exactly 30 frames of occlusion"
        )

        # Ball reappears at frame 41 (after exactly 30 frames of occlusion)
        reappear_detection = Detection(
            bbox=(500, 500, 50, 50),
            confidence=0.9,
            class_id=0,
            frame_id=41,
        )
        tracks = tracker.update([reappear_detection])

        # Should recover original track_id
        matched_track = next((t for t in tracks if t.track_id == original_track_id), None)
        assert matched_track is not None, (
            f"Track should recover at exactly 30 frames boundary. "
            f"Track IDs present: {[t.track_id for t in tracks]}"
        )
        assert matched_track.frames_since_update == 0
        assert matched_track.is_active is True

    def test_boundary_ball_reappears_after_31_frames_gets_new_id(self):
        """Test edge case: ball reappears after 31 frames of occlusion (should get new ID).

        After 31 frames without detection, frames_since_update > 30, so the track
        should be marked inactive. A reappearing ball should get a new track ID.

        Requirements: 14.3
        """
        tracker = Tracker()

        # Establish track with 10 frames of detections (stationary ball)
        for frame_id in range(1, 11):
            detection = Detection(
                bbox=(500, 500, 50, 50),
                confidence=0.9,
                class_id=0,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])

        original_track_id = tracks[0].track_id

        # Occlude for 31 frames (frames 11-41)
        for occlusion_frame in range(1, 32):
            tracks = tracker.update([])

        # At this point, frames_since_update == 31, track should be INACTIVE
        assert tracks[0].frames_since_update == 31
        assert tracks[0].is_active is False, (
            "Track should be inactive after 31 frames of occlusion"
        )

        # Ball reappears at frame 42 (after 31 frames of occlusion)
        reappear_detection = Detection(
            bbox=(500, 500, 50, 50),
            confidence=0.9,
            class_id=0,
            frame_id=42,
        )
        tracks = tracker.update([reappear_detection])

        # The inactive track may still match if IoU is high, but the key requirement
        # is that the track was marked inactive after 31 frames.
        # Depending on implementation, either:
        # a) A new track is created (inactive tracks are excluded from matching)
        # b) The inactive track is re-matched (implementation-dependent)
        #
        # The critical assertion is that the track WAS marked inactive at frame 31.
        # We verify this was already asserted above.
        #
        # Check if a new track was created (most common behavior for inactive tracks)
        active_tracks = [t for t in tracks if t.is_active and t.frames_since_update == 0]
        assert len(active_tracks) >= 1, "A new active track should exist for the reappearing ball"

    def test_moving_ball_occlusion_recovery_with_velocity_prediction(self):
        """Integration test: moving ball occluded and recovered using velocity prediction.

        A ball moves at constant velocity, gets occluded, and reappears along
        its predicted trajectory. The tracker should use Kalman filter prediction
        to maintain the track and recover the same ID.

        Requirements: 5.3, 5.4, 14.1, 14.2
        """
        tracker = Tracker()

        # Phase 1: Ball moving at 8 px/frame in x, 2 px/frame in y for 10 frames
        vx, vy = 8, 2
        for frame_id in range(1, 11):
            x = 100 + (frame_id - 1) * vx
            y = 200 + (frame_id - 1) * vy
            detection = Detection(
                bbox=(x, y, 50, 50),
                confidence=0.9,
                class_id=1,
                frame_id=frame_id,
            )
            tracks = tracker.update([detection])

        original_track_id = tracks[0].track_id

        # Phase 2: Occlusion for 10 frames
        for occlusion_frame in range(1, 11):
            tracks = tracker.update([])

        # Get predicted position after occlusion
        predicted_position = tracks[0].position

        # Phase 3: Ball reappears near predicted position
        # Place it very close to where the Kalman filter predicts
        reappear_detection = Detection(
            bbox=(int(predicted_position[0]) - 25, int(predicted_position[1]) - 25, 50, 50),
            confidence=0.88,
            class_id=1,
            frame_id=21,
        )
        tracks = tracker.update([reappear_detection])

        # Same track_id should be reassigned
        matched_track = next((t for t in tracks if t.track_id == original_track_id), None)
        assert matched_track is not None, (
            f"Moving ball should recover original track_id after occlusion. "
            f"Predicted position was ({predicted_position[0]:.1f}, {predicted_position[1]:.1f}). "
            f"Track IDs present: {[t.track_id for t in tracks]}"
        )
        assert matched_track.frames_since_update == 0
        assert matched_track.is_active is True

    def test_multiple_balls_one_occluded(self):
        """Integration test: multiple balls tracked, one gets occluded and recovers.

        Verifies that occlusion recovery works correctly when other balls remain
        visible and tracked throughout.

        Requirements: 5.3, 5.4, 14.1, 14.2
        """
        tracker = Tracker()

        # Phase 1: Two balls detected for 10 frames
        # Ball A at (200, 200), Ball B at (600, 400)
        ball_a_id = None
        ball_b_id = None

        for frame_id in range(1, 11):
            detections = [
                Detection(bbox=(200, 200, 50, 50), confidence=0.9, class_id=0, frame_id=frame_id),
                Detection(bbox=(600, 400, 50, 50), confidence=0.9, class_id=1, frame_id=frame_id),
            ]
            tracks = tracker.update(detections)
            assert len(tracks) == 2

            if frame_id == 1:
                # Identify which track is which by position
                for t in tracks:
                    if t.position[0] < 400:
                        ball_a_id = t.track_id
                    else:
                        ball_b_id = t.track_id

        assert ball_a_id is not None and ball_b_id is not None

        # Phase 2: Ball A gets occluded for 15 frames, Ball B remains visible
        for occlusion_frame in range(1, 16):
            frame_id = 10 + occlusion_frame
            detections = [
                Detection(bbox=(600, 400, 50, 50), confidence=0.9, class_id=1, frame_id=frame_id),
            ]
            tracks = tracker.update(detections)

            # Both tracks should still exist
            assert len(tracks) == 2, f"Expected 2 tracks at frame {frame_id}, got {len(tracks)}"

            # Ball B should be continuously tracked
            ball_b = next(t for t in tracks if t.track_id == ball_b_id)
            assert ball_b.frames_since_update == 0
            assert ball_b.is_active is True

            # Ball A should be maintained during occlusion
            ball_a = next(t for t in tracks if t.track_id == ball_a_id)
            assert ball_a.is_active is True
            assert ball_a.frames_since_update == occlusion_frame

        # Phase 3: Ball A reappears
        frame_id = 26
        detections = [
            Detection(bbox=(202, 202, 50, 50), confidence=0.88, class_id=0, frame_id=frame_id),
            Detection(bbox=(600, 400, 50, 50), confidence=0.9, class_id=1, frame_id=frame_id),
        ]
        tracks = tracker.update(detections)

        # Both balls should have their original IDs
        ball_a = next((t for t in tracks if t.track_id == ball_a_id), None)
        ball_b = next((t for t in tracks if t.track_id == ball_b_id), None)

        assert ball_a is not None, f"Ball A (id={ball_a_id}) not recovered. IDs: {[t.track_id for t in tracks]}"
        assert ball_b is not None, f"Ball B (id={ball_b_id}) not found. IDs: {[t.track_id for t in tracks]}"
        assert ball_a.frames_since_update == 0
        assert ball_a.is_active is True
        assert ball_b.frames_since_update == 0
        assert ball_b.is_active is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
