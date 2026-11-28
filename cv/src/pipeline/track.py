import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Represents a tracked ball across frames.
    
    Attributes:
        track_id: Stable track ID
        bbox: Current bounding box (x, y, width, height)
        position: Center position (x, y)
        velocity: Velocity vector (vx, vy)
        trajectory: Position history (max 60 frames)
        confidence: Track confidence
        frames_since_update: Frames without detection
        is_active: Active/inactive status
        kalman_filter: Kalman filter for state estimation
    """
    track_id: int
    bbox: Tuple[int, int, int, int]
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    confidence: float = 1.0
    frames_since_update: int = 0
    is_active: bool = True
    kalman_filter: Optional[KalmanFilter] = None
    class_id: int = 0
    color_name: str = ""


class Tracker:
    """Multi-object tracker using Kalman filtering and Hungarian algorithm.
    
    This class maintains stable track IDs across frames, handles occlusions,
    and predicts ball positions using a constant velocity motion model.
    """
    
    def __init__(
        self,
        table_bounds: Optional[Dict[str, float]] = None,
        restrict_to_table: bool = False,
    ) -> None:
        """Initialize the tracker with empty state.
        
        Sets up Kalman filter parameters, initializes track list and ID counter.
        """
        # Kalman filter configuration
        # State vector: [x, y, vx, vy] (position and velocity)
        # Measurement vector: [x, y] (only position is measured)
        self.process_noise = 0.01  # Motion model uncertainty
        self.measurement_noise = 0.1  # Detection uncertainty
        
        # Optional table bounds restriction so only detections/tracks on the table are processed
        self.table_bounds: Optional[Dict[str, float]] = table_bounds
        self.restrict_to_table: bool = restrict_to_table
        
        # Track management
        self.tracks: List[Track] = []
        self.next_track_id = 0
        
        # Tracking parameters
        self.max_frames_to_skip = 30  # Maximum frames to maintain track without detection
        self.max_trajectory_length = 60  # Maximum trajectory history length
        self.min_iou_threshold = 0.3  # Minimum IoU for track-detection association
        self.occlusion_recovery_iou_threshold = 0.5  # Higher IoU threshold for occlusion recovery
        self.velocity_smoothing_window = 5  # Window size for velocity moving average
        
        logger.info("Tracker initialized with Kalman filter")
        logger.info(f"Configuration - Process noise: {self.process_noise}, "
                   f"Measurement noise: {self.measurement_noise}, "
                   f"Max frames to skip: {self.max_frames_to_skip}, "
                   f"Max trajectory length: {self.max_trajectory_length}")
    
    def _create_kalman_filter(self, initial_position: Tuple[float, float]) -> KalmanFilter:
        """Create a Kalman filter for a new track.
        
        Args:
            initial_position: Initial (x, y) position
            
        Returns:
            Configured KalmanFilter instance
        """
        # Create Kalman filter with 4D state (x, y, vx, vy) and 2D measurement (x, y)
        kf = KalmanFilter(dim_x=4, dim_z=2)
        
        # State transition matrix (constant velocity model)
        # x_new = x + vx * dt
        # y_new = y + vy * dt
        # vx_new = vx
        # vy_new = vy
        dt = 1.0  # Time step (1 frame)
        kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix (we only measure position, not velocity)
        kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Process noise covariance matrix
        # Higher values mean we trust the model less
        kf.Q = np.eye(4) * self.process_noise
        
        # Measurement noise covariance matrix
        # Higher values mean we trust the measurements less
        kf.R = np.eye(2) * self.measurement_noise
        
        # Initial state covariance (uncertainty in initial state)
        kf.P = np.eye(4) * 1.0
        
        # Initialize state with position and zero velocity
        kf.x = np.array([initial_position[0], initial_position[1], 0.0, 0.0])
        
        return kf

    def _compute_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Compute Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            bbox1: First bounding box (x, y, width, height)
            bbox2: Second bounding box (x, y, width, height)
            
        Returns:
            IoU value between 0 and 1
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Compute intersection rectangle
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        # Check if there is an intersection
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        # Compute intersection area
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Compute union area
        bbox1_area = w1 * h1
        bbox2_area = w2 * h2
        union_area = bbox1_area + bbox2_area - intersection_area
        
        # Avoid division by zero
        if union_area == 0:
            return 0.0
        
        # Compute IoU
        iou = intersection_area / union_area
        return iou

    def _bbox_from_position(self, position: Tuple[float, float], avg_size: Tuple[int, int] = (50, 50)) -> Tuple[int, int, int, int]:
        """Create a bounding box from a center position.
        
        Args:
            position: Center position (x, y)
            avg_size: Average ball size (width, height)
            
        Returns:
            Bounding box (x, y, width, height)
        """
        x_center, y_center = position
        width, height = avg_size
        
        x = int(x_center - width / 2)
        y = int(y_center - height / 2)
        
        return (x, y, width, height)

    def _detection_to_position(self, detection) -> Tuple[float, float]:
        """Extract center position from a detection.
        
        Args:
            detection: Detection object with bbox attribute
            
        Returns:
            Center position (x, y)
        """
        x, y, w, h = detection.bbox
        x_center = x + w / 2
        y_center = y + h / 2
        return (x_center, y_center)

    def _is_inside_table(self, position: Tuple[float, float]) -> bool:
        """Check whether a position lies inside the configured table bounds."""
        if self.table_bounds is None:
            return True
        x, y = position
        return (
            self.table_bounds["x_min"] <= x <= self.table_bounds["x_max"]
            and self.table_bounds["y_min"] <= y <= self.table_bounds["y_max"]
        )
    
    def _compute_velocity_from_trajectory(self, trajectory: List[Tuple[float, float]]) -> Tuple[float, float]:
        """Compute velocity using moving average over last N frames.
        
        Args:
            trajectory: List of position history (x, y) tuples
            
        Returns:
            Velocity vector (vx, vy) computed as moving average
        """
        if len(trajectory) < 2:
            return (0.0, 0.0)
        
        # Use last N positions for velocity computation (default 5 frames)
        window_size = min(self.velocity_smoothing_window, len(trajectory))
        recent_positions = trajectory[-window_size:]
        
        # Compute frame-to-frame displacements
        displacements = []
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i-1][0]
            dy = recent_positions[i][1] - recent_positions[i-1][1]
            displacements.append((dx, dy))
        
        if not displacements:
            return (0.0, 0.0)
        
        # Compute moving average of displacements
        avg_vx = sum(d[0] for d in displacements) / len(displacements)
        avg_vy = sum(d[1] for d in displacements) / len(displacements)
        
        return (avg_vx, avg_vy)

    def update(self, detections):
        """Update tracks with new detections using Kalman filtering and Hungarian algorithm.
        
        This method implements the complete tracking pipeline:
        1. Prediction: Predict next position for all existing tracks
        2. Association: Match predicted tracks with new detections using IoU
        3. Update: Update matched tracks, create new tracks, handle unmatched tracks
        
        Args:
            detections: List of Detection objects from the current frame
            
        Returns:
            List of Track objects representing current tracked balls
        """
        # Filter incoming detections strictly to the detected table bounds when configured
        if self.table_bounds is not None and detections:
            detections = [
                d for d in detections
                if self._is_inside_table(self._detection_to_position(d))
            ]

        # Phase 1: Prediction - predict next position for all existing tracks
        predicted_bboxes = []
        for track in self.tracks:
            if track.kalman_filter is not None:
                # Predict next state using Kalman filter
                track.kalman_filter.predict()
                
                # Extract predicted position from state vector [x, y, vx, vy]
                predicted_x = track.kalman_filter.x[0]
                predicted_y = track.kalman_filter.x[1]
                predicted_position = (predicted_x, predicted_y)
                
                # Create predicted bounding box using average ball size from current bbox
                _, _, w, h = track.bbox
                predicted_bbox = self._bbox_from_position(predicted_position, (w, h))
                predicted_bboxes.append(predicted_bbox)
            else:
                # If no Kalman filter (shouldn't happen), use current bbox
                predicted_bboxes.append(track.bbox)
        
        # Phase 2: Association - compute IoU between predicted tracks and new detections
        num_tracks = len(self.tracks)
        num_detections = len(detections)
        
        if num_tracks == 0 and num_detections == 0:
            # No tracks and no detections - return empty list
            return []
        
        if num_tracks == 0:
            # No existing tracks - create new tracks for all detections
            seen_colors = set()
            for detection in detections:
                d_color = getattr(detection, "color_name", "")
                if self.restrict_to_table and d_color in ("white", "yellow", "red"):
                    if d_color in seen_colors:
                        continue
                    seen_colors.add(d_color)
                self._create_new_track(detection)
            return self.tracks
        
        if num_detections == 0:
            # No detections - increment frames_since_update for all tracks
            for track in self.tracks:
                track.frames_since_update += 1
                
                # Add predicted position to trajectory
                if track.kalman_filter is not None:
                    predicted_position = (track.kalman_filter.x[0], track.kalman_filter.x[1])
                    if self.restrict_to_table and not self._is_inside_table(predicted_position):
                        track.is_active = False
                        continue
                    track.position = predicted_position
                    track.trajectory.append(predicted_position)
                    if len(track.trajectory) > self.max_trajectory_length:
                        track.trajectory.pop(0)
                
                # Mark inactive if too many frames without detection
                if track.frames_since_update > self.max_frames_to_skip:
                    track.is_active = False
                    logger.warning(
                        f"Track {track.track_id} lost after occlusion — marked inactive "
                        f"after {track.frames_since_update} frames without detection "
                        f"(max_age={self.max_frames_to_skip}). "
                        f"Last known position: ({track.position[0]:.1f}, {track.position[1]:.1f})"
                    )
            return self.tracks
        
        # Build cost matrix for Hungarian algorithm
        # Cost = 1 - IoU (lower cost = better match)
        cost_matrix = np.zeros((num_tracks, num_detections))
        
        for i, predicted_bbox in enumerate(predicted_bboxes):
            t_color = getattr(self.tracks[i], "color_name", "")
            for j, detection in enumerate(detections):
                d_color = getattr(detection, "color_name", "")
                if self.restrict_to_table and t_color and d_color and t_color != d_color:
                    cost_matrix[i, j] = 1.0
                    continue
                iou = self._compute_iou(predicted_bbox, detection.bbox)
                cost_matrix[i, j] = 1.0 - iou  # Convert IoU to cost
        
        # Phase 3: Solve assignment problem using Hungarian algorithm
        # linear_sum_assignment finds the optimal assignment that minimizes total cost
        track_indices, detection_indices = linear_sum_assignment(cost_matrix)
        
        # Filter matches by IoU threshold
        # Use higher threshold for occluded tracks (occlusion recovery)
        matched_tracks = []
        matched_detections = []
        
        for track_idx, detection_idx in zip(track_indices, detection_indices):
            iou = 1.0 - cost_matrix[track_idx, detection_idx]
            track = self.tracks[track_idx]
            
            # Use higher IoU threshold for tracks that have been occluded
            # This ensures we only reassign the original ID if the ball reappears
            # within the predicted region with high confidence
            if track.frames_since_update > 0:
                # Track was occluded - use stricter threshold for recovery
                threshold = self.occlusion_recovery_iou_threshold
            else:
                # Normal tracking - use standard threshold
                threshold = self.min_iou_threshold
            
            if iou > threshold:
                matched_tracks.append(track_idx)
                matched_detections.append(detection_idx)
        
        # Identify unmatched tracks and detections
        unmatched_tracks = [i for i in range(num_tracks) if i not in matched_tracks]
        unmatched_detections = [i for i in range(num_detections) if i not in matched_detections]

        # In 5-pin table mode (1 white, 1 yellow, 1 red ball), fast shots move >30px/frame (IoU=0).
        # Associate still-unmatched tracks with the closest unmatched detection of the same ball color.
        if self.restrict_to_table and unmatched_tracks and unmatched_detections:
            for track_idx in list(unmatched_tracks):
                track = self.tracks[track_idx]
                t_color = getattr(track, "color_name", "")
                if t_color not in ("white", "yellow", "red"):
                    continue
                best_det_idx = None
                best_dist = 280.0
                for det_idx in unmatched_detections:
                    det = detections[det_idx]
                    if getattr(det, "color_name", "") != t_color:
                        continue
                    d_pos = self._detection_to_position(det)
                    dist = ((track.position[0] - d_pos[0]) ** 2 + (track.position[1] - d_pos[1]) ** 2) ** 0.5
                    if dist <= best_dist:
                        best_dist = dist
                        best_det_idx = det_idx
                if best_det_idx is not None:
                    matched_tracks.append(track_idx)
                    matched_detections.append(best_det_idx)
                    unmatched_tracks.remove(track_idx)
                    unmatched_detections.remove(best_det_idx)
        
        # Log matching results
        logger.debug(f"Tracking - Matched: {len(matched_tracks)}, "
                    f"Unmatched tracks: {len(unmatched_tracks)}, "
                    f"Unmatched detections: {len(unmatched_detections)}")
        
        # Phase 4: Update matched tracks with new detections (Kalman filter update)
        for i, track_idx in enumerate(matched_tracks):
            track = self.tracks[track_idx]
            detection_idx = matched_detections[i]
            detection = detections[detection_idx]
            
            # Log occlusion recovery if track was previously unmatched
            if track.frames_since_update > 0:
                logger.info(f"Occlusion recovery: Track {track.track_id} recovered after "
                          f"{track.frames_since_update} frames without detection")
            
            # Update Kalman filter with measurement
            if track.kalman_filter is not None:
                # Get detection center position as measurement
                measurement_position = self._detection_to_position(detection)
                measurement = np.array([measurement_position[0], measurement_position[1]])
                prev_pos = track.position
                jump_dist = (
                    (measurement_position[0] - prev_pos[0]) ** 2
                    + (measurement_position[1] - prev_pos[1]) ** 2
                ) ** 0.5
                
                # Update Kalman filter with measurement
                track.kalman_filter.update(measurement)
                if self.restrict_to_table and jump_dist > 12.0:
                    # Snap state to exact ball measurement during fast cue shots / rebounds
                    dt = max(1, track.frames_since_update + 1)
                    track.kalman_filter.x[0] = measurement_position[0]
                    track.kalman_filter.x[1] = measurement_position[1]
                    track.kalman_filter.x[2] = (measurement_position[0] - prev_pos[0]) / dt
                    track.kalman_filter.x[3] = (measurement_position[1] - prev_pos[1]) / dt
                
                # Extract updated state from Kalman filter
                track.position = (track.kalman_filter.x[0], track.kalman_filter.x[1])
                track.velocity = (track.kalman_filter.x[2], track.kalman_filter.x[3])
            else:
                # Fallback if no Kalman filter
                track.position = self._detection_to_position(detection)
            
            # Update bounding box with detection
            track.bbox = detection.bbox
            
            # Update confidence and ball color metadata
            track.confidence = detection.confidence
            if hasattr(detection, "class_id"):
                track.class_id = detection.class_id
            if getattr(detection, "color_name", ""):
                track.color_name = detection.color_name
            
            # Reset frames_since_update
            track.frames_since_update = 0
            
            # Store last 60 positions in trajectory history (circular buffer)
            track.trajectory.append(track.position)
            if len(track.trajectory) > self.max_trajectory_length:
                track.trajectory.pop(0)  # Remove oldest position
            
            # Compute velocity using moving average over last 5 frames
            if len(track.trajectory) >= 2:
                track.velocity = self._compute_velocity_from_trajectory(track.trajectory)
            
            # Ensure track is active
            track.is_active = True
            
            logger.debug(f"Updated track {track.track_id} at position {track.position}, "
                        f"velocity {track.velocity}, trajectory length {len(track.trajectory)}")
        
        # Phase 5: Handle unmatched tracks (increment frames_since_update, mark inactive if > 30 frames)
        for track_idx in unmatched_tracks:
            track = self.tracks[track_idx]
            
            # Increment frames_since_update
            track.frames_since_update += 1
            
            # Add predicted position to trajectory (from Kalman filter prediction)
            if track.kalman_filter is not None:
                predicted_position = (track.kalman_filter.x[0], track.kalman_filter.x[1])
                if self.restrict_to_table and not self._is_inside_table(predicted_position):
                    track.is_active = False
                    continue
                track.position = predicted_position
                track.trajectory.append(predicted_position)
                if len(track.trajectory) > self.max_trajectory_length:
                    track.trajectory.pop(0)
            
            # Mark tracks inactive if frames_since_update > 30 frames
            if track.frames_since_update > self.max_frames_to_skip:
                track.is_active = False
                logger.warning(
                    f"Track {track.track_id} lost after occlusion — marked inactive "
                    f"after {track.frames_since_update} frames without detection "
                    f"(max_age={self.max_frames_to_skip}). "
                    f"Last known position: ({track.position[0]:.1f}, {track.position[1]:.1f})"
                )
            else:
                logger.debug(f"Track {track.track_id} unmatched, frames_since_update={track.frames_since_update}")
        
        # Phase 6: Create new tracks for unmatched detections with unique IDs
        for detection_idx in unmatched_detections:
            det = detections[detection_idx]
            d_color = getattr(det, "color_name", "")
            if self.restrict_to_table and d_color in ("white", "yellow", "red"):
                if any(getattr(t, "color_name", "") == d_color for t in self.tracks):
                    continue
            self._create_new_track(det)
        
        return self.tracks

    def _create_new_track(self, detection) -> Track:
        """Create a new track from a detection.
        
        Args:
            detection: Detection object to create track from
            
        Returns:
            New Track object
        """
        # Extract position from detection
        position = self._detection_to_position(detection)
        
        # Create Kalman filter for the new track
        kf = self._create_kalman_filter(position)
        
        # Create new track
        track = Track(
            track_id=self.next_track_id,
            bbox=detection.bbox,
            position=position,
            velocity=(0.0, 0.0),  # Initial velocity is zero
            trajectory=[position],
            confidence=detection.confidence,
            frames_since_update=0,
            is_active=True,
            kalman_filter=kf,
            class_id=getattr(detection, "class_id", 0),
            color_name=getattr(detection, "color_name", ""),
        )
        
        self.tracks.append(track)
        self.next_track_id += 1
        
        logger.debug(f"Created new track {track.track_id} at position {position}")
        
        return track
