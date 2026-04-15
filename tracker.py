"""
============================================================
SENTINEL AI - Object Tracking Module (SORT / DeepSORT)
============================================================
Persistent ID assignment across frames using Kalman filtering
and Hungarian algorithm for optimal assignment.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, deque
from loguru import logger

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from modules.detector import Detection


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class TrackedObject:
    """Represents a persistently tracked object across frames."""
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    confidence: float
    age: int = 0                    # Total frames this track has existed
    hits: int = 1                   # Consecutive detection hits
    time_since_update: int = 0      # Frames since last detection
    is_confirmed: bool = False      # Track is confirmed (enough hits)

    # Movement history
    position_history: deque = field(default_factory=lambda: deque(maxlen=60))
    velocity: Tuple[float, float] = (0.0, 0.0)   # vx, vy in pixels/frame
    speed: float = 0.0              # Overall speed magnitude
    path_length: float = 0.0       # Total distance traveled

    # Behavior state
    behaviors: List[str] = field(default_factory=list)
    suspicion_score: float = 0.0
    suspicion_level: str = 'Normal'

    # Timing
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    loiter_start_frame: Optional[int] = None

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update_position(self, frame_number: int):
        """Record current center position."""
        cx, cy = self.center
        self.position_history.append((cx, cy, frame_number))
        self.last_seen_frame = frame_number

        # Calculate velocity (last 5 positions)
        if len(self.position_history) >= 2:
            prev = self.position_history[-2]
            dx = cx - prev[0]
            dy = cy - prev[1]
            self.velocity = (dx, dy)
            self.speed = np.sqrt(dx ** 2 + dy ** 2)

            # Accumulate path length
            self.path_length += self.speed


# ─── Kalman Filter ────────────────────────────────────────────────────────────

class KalmanBoxTracker:
    """
    Kalman filter for bounding box state estimation.
    State: [cx, cy, s, r, vcx, vcy, vs] where s=area, r=aspect ratio
    """
    _id_counter = 0

    def __init__(self, bbox: Tuple, class_name: str):
        KalmanBoxTracker._id_counter += 1
        self.id = KalmanBoxTracker._id_counter
        self.class_name = class_name
        self.age = 0
        self.hits = 0
        self.hit_streak = 0
        self.time_since_update = 0

        # State vector: [cx, cy, s, r, vcx, vcy, vs]
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        s = (x2 - x1) * (y2 - y1)
        r = (x2 - x1) / float(y2 - y1 + 1e-6)

        self.x = np.array([[cx], [cy], [s], [r], [0.], [0.], [0.]])

        # Transition matrix F
        self.F = np.eye(7)
        self.F[0, 4] = 1  # cx += vcx
        self.F[1, 5] = 1  # cy += vcy
        self.F[2, 6] = 1  # s  += vs

        # Measurement matrix H
        self.H = np.eye(4, 7)

        # Covariance matrices
        self.P = np.diag([10., 10., 10., 10., 1e4, 1e4, 1e4])
        self.Q = np.diag([1., 1., 1., 1., 1e-2, 1e-2, 1e-4])
        self.R = np.diag([1., 1., 10., 10.])

    def predict(self) -> np.ndarray:
        """Kalman predict step."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self._to_bbox()

    def update(self, bbox: Tuple):
        """Kalman update step with new measurement."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        s = (x2 - x1) * (y2 - y1)
        r = (x2 - x1) / float(y2 - y1 + 1e-6)
        z = np.array([[cx], [cy], [s], [r]])

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

    def _to_bbox(self) -> Tuple[float, float, float, float]:
        """Convert state to (x1, y1, x2, y2)."""
        cx, cy, s, r = self.x[0, 0], self.x[1, 0], self.x[2, 0], self.x[3, 0]
        w = np.sqrt(max(s * r, 0))
        h = s / (w + 1e-6)
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# ─── IoU Helper ───────────────────────────────────────────────────────────────

def compute_iou(boxA: Tuple, boxB: Tuple) -> float:
    """Compute Intersection over Union for two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


# ─── SORT Tracker ─────────────────────────────────────────────────────────────

class SORTTracker:
    """
    Simple Online and Realtime Tracking (SORT).
    Kalman filter + Hungarian algorithm for multi-object tracking.
    """

    def __init__(self, max_age: int = 30, min_hits: int = 3,
                 iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        logger.info(f"SORT Tracker initialized (max_age={max_age}, min_hits={min_hits})")

    @classmethod
    def reset_ids(cls):
        KalmanBoxTracker._id_counter = 0

    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Update tracker with new detections.
        Returns detections with assigned track_ids.
        """
        self.frame_count += 1

        # Predict all existing trackers
        predicted_boxes = []
        for tracker in self.trackers:
            pred = tracker.predict()
            predicted_boxes.append(pred)

        # Match detections to trackers via IoU matrix
        matched, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted_boxes
        )

        # Update matched trackers
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(detections[det_idx].bbox)
            self.trackers[trk_idx].class_name = detections[det_idx].class_name

        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            self.trackers.append(KalmanBoxTracker(det.bbox, det.class_name))

        # Remove dead trackers
        self.trackers = [t for t in self.trackers
                         if t.time_since_update < self.max_age]

        # Build output: only return confirmed tracks
        result = []
        for i, det in enumerate(detections):
            # Find the tracker assigned to this detection
            assigned_id = None
            for j, (di, ti) in enumerate(matched):
                if di == i:
                    t = self.trackers[ti] if ti < len(self.trackers) else None
                    if t and t.hit_streak >= self.min_hits:
                        assigned_id = t.id
                    break

            det.track_id = assigned_id
            if assigned_id is not None:
                result.append(det)
            else:
                result.append(det)  # Include unconfirmed with None track_id

        return result

    def _associate(self, detections: List[Detection],
                   predicted_boxes: List) -> Tuple:
        """Associate detections with predicted tracker boxes using IoU + Hungarian."""
        n_dets = len(detections)
        n_trks = len(predicted_boxes)

        if n_trks == 0:
            return [], list(range(n_dets)), []
        if n_dets == 0:
            return [], [], list(range(n_trks))

        # Build IoU matrix
        iou_matrix = np.zeros((n_dets, n_trks))
        for d, det in enumerate(detections):
            for t, pred in enumerate(predicted_boxes):
                iou_matrix[d, t] = compute_iou(det.bbox, pred)

        if SCIPY_AVAILABLE:
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_pairs = [(r, c) for r, c in zip(row_ind, col_ind)
                             if iou_matrix[r, c] >= self.iou_threshold]
        else:
            # Greedy fallback
            matched_pairs = []
            used_dets, used_trks = set(), set()
            sorted_idx = np.argsort(-iou_matrix, axis=None)
            for idx in sorted_idx:
                d, t = divmod(idx, n_trks)
                if d in used_dets or t in used_trks:
                    continue
                if iou_matrix[d, t] >= self.iou_threshold:
                    matched_pairs.append((d, t))
                    used_dets.add(d)
                    used_trks.add(t)

        matched_dets = {m[0] for m in matched_pairs}
        matched_trks = {m[1] for m in matched_pairs}
        unmatched_dets = [i for i in range(n_dets) if i not in matched_dets]
        unmatched_trks = [i for i in range(n_trks) if i not in matched_trks]

        return matched_pairs, unmatched_dets, unmatched_trks

    @property
    def active_track_count(self) -> int:
        return sum(1 for t in self.trackers if t.hit_streak >= self.min_hits)


# ─── Track Manager ────────────────────────────────────────────────────────────

class TrackManager:
    """
    High-level manager for persistent TrackedObject records.
    Stores movement history, computes speeds, manages lifecycle.
    """

    def __init__(self):
        self.tracks: Dict[int, TrackedObject] = {}
        self.lost_tracks: Dict[int, TrackedObject] = {}  # recently lost
        self._frame_number = 0

    def update(self, detections: List[Detection]) -> Dict[int, TrackedObject]:
        """Sync tracked objects with current detections."""
        self._frame_number += 1
        active_ids = set()

        for det in detections:
            if det.track_id is None:
                continue

            tid = det.track_id
            active_ids.add(tid)

            if tid not in self.tracks:
                # New track
                self.tracks[tid] = TrackedObject(
                    track_id=tid,
                    class_name=det.class_name,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    first_seen_frame=self._frame_number,
                    last_seen_frame=self._frame_number,
                )
                self.tracks[tid].position_history = deque(maxlen=60)
            else:
                # Update existing
                t = self.tracks[tid]
                t.bbox = det.bbox
                t.confidence = det.confidence
                t.age += 1
                t.hits += 1
                t.time_since_update = 0
                if t.hits >= 3:
                    t.is_confirmed = True

            self.tracks[tid].update_position(self._frame_number)

        # Mark missing tracks
        for tid in list(self.tracks.keys()):
            if tid not in active_ids:
                t = self.tracks[tid]
                t.time_since_update += 1
                if t.time_since_update > 60:
                    self.lost_tracks[tid] = self.tracks.pop(tid)

        return self.tracks

    def get_trajectory(self, track_id: int) -> List[Tuple[float, float]]:
        """Return position history for a track."""
        if track_id in self.tracks:
            return [(p[0], p[1]) for p in self.tracks[track_id].position_history]
        return []

    def get_all_positions(self) -> List[Tuple[float, float]]:
        """Get all current center positions (for heatmap)."""
        positions = []
        for t in self.tracks.values():
            if t.is_confirmed:
                positions.append(t.center)
        return positions
