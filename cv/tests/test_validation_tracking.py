"""Tracking accuracy validation test using MOTA metric.

Uses the synthetic frame generator to create a tracking sequence with known
ball positions, then verifies the tracker maintains correct associations.

MOTA (Multiple Object Tracking Accuracy) is computed as:
    MOTA = 1 - (FP + FN + ID_switches) / total_ground_truth_objects

Since we feed perfect detections derived from ground truth, the tracker
should achieve very high MOTA (>= 80%).

Validates: Requirements 5.2, 17.4
"""

import math

import pytest

from cv.src.pipeline.detect import Detection
from cv.src.pipeline.track import Tracker
from cv.tests.fixtures.generate_test_frames import TestFrameGenerator


def _ground_truth_to_detections(ground_truth_entries, frame_id: int) -> list:
    """Convert ground truth entries to Detection objects.

    Args:
        ground_truth_entries: List of GroundTruthEntry from the frame generator.
        frame_id: Current frame number.

    Returns:
        List of Detection objects matching the ground truth.
    """
    detections = []
    for gt in ground_truth_entries:
        det = Detection(
            bbox=gt.bbox,
            confidence=0.95,
            class_id=gt.class_id,
            frame_id=frame_id,
        )
        detections.append(det)
    return detections


def _euclidean_distance(pos1, pos2) -> float:
    """Compute Euclidean distance between two (x, y) positions."""
    return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)


def _compute_mota(
    ground_truth_per_frame: list,
    tracked_positions_per_frame: list,
    distance_threshold: float = 50.0,
) -> dict:
    """Compute MOTA (Multiple Object Tracking Accuracy).

    For each frame, matches tracked positions to ground truth positions using
    nearest-neighbor assignment with a distance threshold. Counts:
    - FP (False Positives): tracked objects with no matching ground truth
    - FN (False Negatives): ground truth objects with no matching track
    - ID switches: when a ground truth object is matched to a different track ID
      than in the previous frame

    Args:
        ground_truth_per_frame: List of lists of (ball_number, (x, y)) per frame.
        tracked_positions_per_frame: List of lists of (track_id, (x, y)) per frame.
        distance_threshold: Maximum distance for a match to be valid.

    Returns:
        Dictionary with MOTA score and component counts.
    """
    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_id_switches = 0

    # Track the previous frame's assignment: gt_id -> track_id
    prev_assignment = {}

    for frame_idx in range(len(ground_truth_per_frame)):
        gt_objects = ground_truth_per_frame[frame_idx]
        tracked_objects = tracked_positions_per_frame[frame_idx]

        total_gt += len(gt_objects)

        # Greedy nearest-neighbor matching
        matched_gt = set()
        matched_tracks = set()
        current_assignment = {}

        # Build distance matrix and sort by distance
        pairs = []
        for gt_idx, (gt_id, gt_pos) in enumerate(gt_objects):
            for tr_idx, (track_id, track_pos) in enumerate(tracked_objects):
                dist = _euclidean_distance(gt_pos, track_pos)
                if dist <= distance_threshold:
                    pairs.append((dist, gt_idx, tr_idx, gt_id, track_id))

        # Sort by distance (greedy assignment)
        pairs.sort(key=lambda p: p[0])

        for dist, gt_idx, tr_idx, gt_id, track_id in pairs:
            if gt_idx in matched_gt or tr_idx in matched_tracks:
                continue
            matched_gt.add(gt_idx)
            matched_tracks.add(tr_idx)
            current_assignment[gt_id] = track_id

        # Count false negatives (unmatched ground truth)
        fn = len(gt_objects) - len(matched_gt)
        total_fn += fn

        # Count false positives (unmatched tracks)
        fp = len(tracked_objects) - len(matched_tracks)
        total_fp += fp

        # Count ID switches
        for gt_id, track_id in current_assignment.items():
            if gt_id in prev_assignment and prev_assignment[gt_id] != track_id:
                total_id_switches += 1

        prev_assignment = current_assignment

    # Compute MOTA
    if total_gt == 0:
        mota = 0.0
    else:
        mota = 1.0 - (total_fp + total_fn + total_id_switches) / total_gt

    return {
        "mota": mota,
        "total_gt": total_gt,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "id_switches": total_id_switches,
    }


class TestTrackingAccuracyValidation:
    """Validation tests for tracking accuracy using MOTA metric."""

    def test_mota_on_synthetic_tracking_sequence(self):
        """Compute MOTA on a synthetic tracking sequence and assert >= 80%.

        Steps:
        1. Generate tracking sequence with known ball positions
        2. Convert ground truth positions to Detection objects
        3. Run Tracker on each frame's detections
        4. Compare tracked positions with ground truth positions
        5. Compute MOTA = 1 - (FP + FN + ID_switches) / total_gt
        6. Assert MOTA >= 80%
        """
        # Step 1: Generate tracking sequence with known ball positions
        generator = TestFrameGenerator()
        num_frames = 50
        num_balls = 5
        sequence = generator.generate_tracking_sequence(
            num_frames=num_frames, num_balls=num_balls
        )

        # Step 2 & 3: Run tracker on detections derived from ground truth
        tracker = Tracker()
        ground_truth_per_frame = []
        tracked_positions_per_frame = []

        for frame_data in sequence:
            # Convert ground truth to detections
            detections = _ground_truth_to_detections(
                frame_data.ground_truth, frame_data.frame_id
            )

            # Record ground truth positions (ball_number, center)
            gt_positions = [
                (gt.ball_number, gt.center) for gt in frame_data.ground_truth
            ]
            ground_truth_per_frame.append(gt_positions)

            # Run tracker
            tracks = tracker.update(detections)

            # Record tracked positions (track_id, position)
            active_tracks = [(t.track_id, t.position) for t in tracks if t.is_active]
            tracked_positions_per_frame.append(active_tracks)

        # Step 4 & 5: Compute MOTA
        results = _compute_mota(
            ground_truth_per_frame,
            tracked_positions_per_frame,
            distance_threshold=50.0,
        )

        # Step 6: Assert MOTA >= 80%
        mota = results["mota"]
        assert mota >= 0.80, (
            f"MOTA = {mota:.4f} (< 0.80). "
            f"FP={results['false_positives']}, "
            f"FN={results['false_negatives']}, "
            f"ID_switches={results['id_switches']}, "
            f"Total GT={results['total_gt']}"
        )

    def test_mota_with_longer_sequence(self):
        """Verify MOTA remains high over a longer tracking sequence (100 frames)."""
        generator = TestFrameGenerator()
        num_frames = 100
        num_balls = 5
        sequence = generator.generate_tracking_sequence(
            num_frames=num_frames, num_balls=num_balls
        )

        tracker = Tracker()
        ground_truth_per_frame = []
        tracked_positions_per_frame = []

        for frame_data in sequence:
            detections = _ground_truth_to_detections(
                frame_data.ground_truth, frame_data.frame_id
            )

            gt_positions = [
                (gt.ball_number, gt.center) for gt in frame_data.ground_truth
            ]
            ground_truth_per_frame.append(gt_positions)

            tracks = tracker.update(detections)
            active_tracks = [(t.track_id, t.position) for t in tracks if t.is_active]
            tracked_positions_per_frame.append(active_tracks)

        results = _compute_mota(
            ground_truth_per_frame,
            tracked_positions_per_frame,
            distance_threshold=50.0,
        )

        mota = results["mota"]
        assert mota >= 0.80, (
            f"MOTA (100 frames) = {mota:.4f} (< 0.80). "
            f"FP={results['false_positives']}, "
            f"FN={results['false_negatives']}, "
            f"ID_switches={results['id_switches']}, "
            f"Total GT={results['total_gt']}"
        )

    def test_no_id_switches_with_perfect_detections(self):
        """With perfect detections from ground truth, ID switches should be minimal."""
        generator = TestFrameGenerator()
        sequence = generator.generate_tracking_sequence(num_frames=50, num_balls=5)

        tracker = Tracker()
        ground_truth_per_frame = []
        tracked_positions_per_frame = []

        for frame_data in sequence:
            detections = _ground_truth_to_detections(
                frame_data.ground_truth, frame_data.frame_id
            )

            gt_positions = [
                (gt.ball_number, gt.center) for gt in frame_data.ground_truth
            ]
            ground_truth_per_frame.append(gt_positions)

            tracks = tracker.update(detections)
            active_tracks = [(t.track_id, t.position) for t in tracks if t.is_active]
            tracked_positions_per_frame.append(active_tracks)

        results = _compute_mota(
            ground_truth_per_frame,
            tracked_positions_per_frame,
            distance_threshold=50.0,
        )

        # With perfect detections, ID switches should be very low
        # Allow at most 2 switches (e.g., from initial frame assignment settling)
        assert results["id_switches"] <= 2, (
            f"Too many ID switches: {results['id_switches']}. "
            f"With perfect detections, the tracker should maintain stable IDs."
        )

    def test_false_negatives_are_minimal(self):
        """With perfect detections, false negatives should be near zero."""
        generator = TestFrameGenerator()
        sequence = generator.generate_tracking_sequence(num_frames=50, num_balls=5)

        tracker = Tracker()
        ground_truth_per_frame = []
        tracked_positions_per_frame = []

        for frame_data in sequence:
            detections = _ground_truth_to_detections(
                frame_data.ground_truth, frame_data.frame_id
            )

            gt_positions = [
                (gt.ball_number, gt.center) for gt in frame_data.ground_truth
            ]
            ground_truth_per_frame.append(gt_positions)

            tracks = tracker.update(detections)
            active_tracks = [(t.track_id, t.position) for t in tracks if t.is_active]
            tracked_positions_per_frame.append(active_tracks)

        results = _compute_mota(
            ground_truth_per_frame,
            tracked_positions_per_frame,
            distance_threshold=50.0,
        )

        # False negatives should be very low with perfect detections
        fn_rate = results["false_negatives"] / results["total_gt"]
        assert fn_rate <= 0.05, (
            f"False negative rate = {fn_rate:.4f} (> 5%). "
            f"FN={results['false_negatives']}, Total GT={results['total_gt']}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
