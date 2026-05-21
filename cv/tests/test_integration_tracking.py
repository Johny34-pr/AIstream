"""Integration tests for multi-ball tracking consistency.

Tests tracking with 5+ simultaneously visible balls using synthetic detections.
Verifies stable track IDs across frames and no ID swaps occur.

Validates: Requirements 5.2, 17.4
"""

import pytest
from cv.src.pipeline.track import Tracker
from cv.src.pipeline.detect import Detection


def _make_detection(x_center: float, y_center: float, frame_id: int,
                    size: int = 40, confidence: float = 0.9,
                    class_id: int = 1) -> Detection:
    """Helper to create a Detection from center coordinates."""
    x = int(x_center - size / 2)
    y = int(y_center - size / 2)
    return Detection(
        bbox=(x, y, size, size),
        confidence=confidence,
        class_id=class_id,
        frame_id=frame_id,
    )


class TestMultiBallTrackingIntegration:
    """Integration tests for multi-ball tracking with 5+ balls."""

    NUM_FRAMES = 35  # More than 30 frames as required

    # Define 7 balls with distinct starting positions and constant velocities
    BALL_CONFIGS = [
        # (start_x, start_y, vx, vy)
        (200, 200, 3, 0),      # Ball 0: moving right
        (400, 150, 0, 2),      # Ball 1: moving down
        (600, 300, -2, 1),     # Ball 2: moving left-down
        (300, 400, 1, -1),     # Ball 3: moving right-up
        (500, 500, -1, -2),    # Ball 4: moving left-up
        (700, 200, 0, 3),      # Ball 5: moving down fast
        (150, 350, 2, 2),      # Ball 6: moving right-down
    ]

    def _generate_detections_for_frame(self, frame_id: int) -> list:
        """Generate synthetic detections for all balls at a given frame."""
        detections = []
        for idx, (sx, sy, vx, vy) in enumerate(self.BALL_CONFIGS):
            x = sx + vx * frame_id
            y = sy + vy * frame_id
            det = _make_detection(x, y, frame_id, class_id=idx % 3)
            detections.append(det)
        return detections

    def test_all_balls_tracked_simultaneously(self):
        """Verify all 7 balls are tracked at the same time across all frames."""
        tracker = Tracker()

        for frame_id in range(self.NUM_FRAMES):
            detections = self._generate_detections_for_frame(frame_id)
            tracks = tracker.update(detections)

            active_tracks = [t for t in tracks if t.is_active]
            assert len(active_tracks) == len(self.BALL_CONFIGS), (
                f"Frame {frame_id}: expected {len(self.BALL_CONFIGS)} active tracks, "
                f"got {len(active_tracks)}"
            )

    def test_stable_track_ids_across_frames(self):
        """Verify each ball maintains the same track_id across all 35 frames."""
        tracker = Tracker()

        # First frame establishes track IDs
        detections = self._generate_detections_for_frame(0)
        tracks = tracker.update(detections)

        # Map each ball index to its initial track_id by matching position
        ball_track_ids = {}
        for idx, (sx, sy, _, _) in enumerate(self.BALL_CONFIGS):
            # Find the track closest to this ball's starting position
            best_track = min(
                tracks,
                key=lambda t: (t.position[0] - sx) ** 2 + (t.position[1] - sy) ** 2,
            )
            ball_track_ids[idx] = best_track.track_id

        # Subsequent frames: verify each ball keeps its track_id
        for frame_id in range(1, self.NUM_FRAMES):
            detections = self._generate_detections_for_frame(frame_id)
            tracks = tracker.update(detections)

            for idx, (sx, sy, vx, vy) in enumerate(self.BALL_CONFIGS):
                expected_x = sx + vx * frame_id
                expected_y = sy + vy * frame_id

                # Find the track closest to the expected position
                best_track = min(
                    tracks,
                    key=lambda t, ex=expected_x, ey=expected_y: (
                        (t.position[0] - ex) ** 2 + (t.position[1] - ey) ** 2
                    ),
                )

                assert best_track.track_id == ball_track_ids[idx], (
                    f"Frame {frame_id}, Ball {idx}: expected track_id "
                    f"{ball_track_ids[idx]}, got {best_track.track_id}. "
                    f"Expected pos=({expected_x}, {expected_y}), "
                    f"actual pos=({best_track.position[0]:.1f}, {best_track.position[1]:.1f})"
                )

    def test_no_id_swaps_between_balls(self):
        """Verify no ID swaps occur — ball A never gets ball B's ID."""
        tracker = Tracker()

        # Run all frames and collect track_id assigned to each spatial ball
        track_id_history = {idx: [] for idx in range(len(self.BALL_CONFIGS))}

        for frame_id in range(self.NUM_FRAMES):
            detections = self._generate_detections_for_frame(frame_id)
            tracks = tracker.update(detections)

            for idx, (sx, sy, vx, vy) in enumerate(self.BALL_CONFIGS):
                expected_x = sx + vx * frame_id
                expected_y = sy + vy * frame_id

                # Find the track closest to the expected position
                best_track = min(
                    tracks,
                    key=lambda t, ex=expected_x, ey=expected_y: (
                        (t.position[0] - ex) ** 2 + (t.position[1] - ey) ** 2
                    ),
                )
                track_id_history[idx].append(best_track.track_id)

        # Each ball should have a single unique track_id across all frames
        for idx, ids in track_id_history.items():
            unique_ids = set(ids)
            assert len(unique_ids) == 1, (
                f"Ball {idx} had ID swaps: unique IDs = {unique_ids}, "
                f"history = {ids}"
            )

        # All balls should have different track IDs (no two balls share an ID)
        final_ids = [ids[0] for ids in track_id_history.values()]
        assert len(set(final_ids)) == len(self.BALL_CONFIGS), (
            f"Some balls share track IDs: {final_ids}"
        )

    def test_track_ids_are_unique_per_frame(self):
        """Verify that within each frame, no two active tracks share the same ID."""
        tracker = Tracker()

        for frame_id in range(self.NUM_FRAMES):
            detections = self._generate_detections_for_frame(frame_id)
            tracks = tracker.update(detections)

            active_ids = [t.track_id for t in tracks if t.is_active]
            assert len(active_ids) == len(set(active_ids)), (
                f"Frame {frame_id}: duplicate track IDs found: {active_ids}"
            )

    def test_positions_are_close_to_expected(self):
        """Verify tracked positions stay close to the true ball positions."""
        tracker = Tracker()
        max_distance = 30.0  # Allow some Kalman filter lag

        for frame_id in range(self.NUM_FRAMES):
            detections = self._generate_detections_for_frame(frame_id)
            tracks = tracker.update(detections)

            for idx, (sx, sy, vx, vy) in enumerate(self.BALL_CONFIGS):
                expected_x = sx + vx * frame_id
                expected_y = sy + vy * frame_id

                best_track = min(
                    tracks,
                    key=lambda t, ex=expected_x, ey=expected_y: (
                        (t.position[0] - ex) ** 2 + (t.position[1] - ey) ** 2
                    ),
                )

                dist = (
                    (best_track.position[0] - expected_x) ** 2
                    + (best_track.position[1] - expected_y) ** 2
                ) ** 0.5

                assert dist < max_distance, (
                    f"Frame {frame_id}, Ball {idx}: tracked position "
                    f"({best_track.position[0]:.1f}, {best_track.position[1]:.1f}) "
                    f"is {dist:.1f}px from expected ({expected_x}, {expected_y})"
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
