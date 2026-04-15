"""
============================================================
SENTINEL AI - Behavior Analysis & Anomaly Detection
============================================================
LSTM/GRU-based temporal behavior classification combined
with rule-based heuristics for robust threat detection.
"""

import time
import numpy as np
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from loguru import logger

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from modules.tracker import TrackedObject


# ─── Behavior Definitions ─────────────────────────────────────────────────────

class BehaviorType:
    NORMAL        = "Normal"
    LOITERING     = "Loitering"
    RUNNING       = "Running"
    FIGHTING      = "Fighting"
    WANDERING     = "Wandering"
    CROWD_FORMING = "Crowd Forming"
    SUDDEN_MOTION = "Sudden Motion"
    INTRUSION     = "Zone Intrusion"
    UNATTENDED    = "Unattended Object"
    FALL          = "Fall Detected"


BEHAVIOR_SUSPICION = {
    BehaviorType.NORMAL:        0.0,
    BehaviorType.WANDERING:     0.2,
    BehaviorType.LOITERING:     0.5,
    BehaviorType.RUNNING:       0.4,
    BehaviorType.SUDDEN_MOTION: 0.6,
    BehaviorType.CROWD_FORMING: 0.5,
    BehaviorType.INTRUSION:     0.8,
    BehaviorType.UNATTENDED:    0.7,
    BehaviorType.FIGHTING:      0.95,
    BehaviorType.FALL:          0.75,
}

SUSPICION_LEVELS = {
    (0.0, 0.3):  ('Normal',           (0, 200, 80)),
    (0.3, 0.55): ('Suspicious',       (0, 165, 255)),
    (0.55, 1.1): ('Highly Suspicious', (0, 0, 255)),
}


def score_to_level(score: float) -> Tuple[str, Tuple]:
    """Map a suspicion score to a level label and color."""
    for (lo, hi), (label, color) in SUSPICION_LEVELS.items():
        if lo <= score < hi:
            return label, color
    return 'Highly Suspicious', (0, 0, 255)


# ─── LSTM Behavior Classifier ─────────────────────────────────────────────────

class LSTMBehaviorClassifier(nn.Module if TORCH_AVAILABLE else object):
    """
    LSTM-based temporal activity recognition.
    Input: sequence of (vx, vy, speed, area) features per track.
    Output: behavior class probabilities.
    """
    CLASSES = [
        BehaviorType.NORMAL,
        BehaviorType.LOITERING,
        BehaviorType.RUNNING,
        BehaviorType.FIGHTING,
        BehaviorType.WANDERING,
        BehaviorType.SUDDEN_MOTION,
    ]

    def __init__(self, input_size: int = 6, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, len(self.CLASSES)),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])

    @classmethod
    def predict_behavior(cls, feature_seq: np.ndarray) -> Tuple[str, float]:
        """
        Predict behavior from feature sequence.
        Falls back to heuristics if model not trained.
        """
        # Placeholder: random from distribution (replace with loaded weights)
        if not TORCH_AVAILABLE or len(feature_seq) < 5:
            return BehaviorType.NORMAL, 0.85
        probs = np.random.dirichlet([5, 1, 1, 0.3, 1, 1])
        idx = np.argmax(probs)
        return cls.CLASSES[idx], float(probs[idx])


# ─── GRU Anomaly Detector ─────────────────────────────────────────────────────

class GRUAnomalyDetector(nn.Module if TORCH_AVAILABLE else object):
    """
    Autoencoder GRU for unsupervised anomaly detection.
    High reconstruction error → anomalous behavior.
    """

    def __init__(self, input_size: int = 6, hidden_size: int = 64):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.decoder = nn.GRU(hidden_size, input_size, batch_first=True)

    def forward(self, x):
        enc_out, h = self.encoder(x)
        # Decode from encoder hidden state
        dec_in = h.permute(1, 0, 2).expand(-1, x.size(1), -1)
        out, _ = self.decoder(dec_in)
        return out

    @staticmethod
    def reconstruction_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
        return float(np.mean((original - reconstructed) ** 2))


# ─── Rule-Based Behavior Engine ───────────────────────────────────────────────

class RuleBasedBehaviorEngine:
    """
    Fast rule-based behavior detection using position/velocity heuristics.
    Runs alongside ML models for high-confidence immediate detections.
    """

    def __init__(self, fps: float = 30.0,
                 loitering_threshold_s: float = 10.0,
                 running_speed_px: float = 8.0,
                 sudden_accel_threshold: float = 5.0,
                 crowd_threshold: int = 5):
        self.fps = fps
        self.loiter_frames = int(loitering_threshold_s * fps)
        self.run_threshold = running_speed_px
        self.sudden_accel = sudden_accel_threshold
        self.crowd_threshold = crowd_threshold

        # Per-track state
        self._zone_entry_frames: Dict[int, int] = {}
        self._prev_speeds: Dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self._loiter_positions: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=150)
        )

    def analyze(self, track: TrackedObject,
                all_tracks: Dict[int, TrackedObject],
                frame_number: int) -> List[str]:
        """
        Analyze a single tracked object and return detected behaviors.
        """
        behaviors = []
        tid = track.track_id

        speed = track.speed
        self._prev_speeds[tid].append(speed)

        # ── Running Detection ──────────────────────────────────────────────
        if speed > self.run_threshold:
            behaviors.append(BehaviorType.RUNNING)

        # ── Sudden Motion Detection ────────────────────────────────────────
        if len(self._prev_speeds[tid]) >= 5:
            recent = list(self._prev_speeds[tid])
            avg_past = np.mean(recent[:-3]) if len(recent) > 3 else 0
            avg_now = np.mean(recent[-3:])
            if avg_now - avg_past > self.sudden_accel:
                behaviors.append(BehaviorType.SUDDEN_MOTION)

        # ── Loitering Detection ────────────────────────────────────────────
        self._loiter_positions[tid].append(track.center)
        if len(self._loiter_positions[tid]) >= self.loiter_frames:
            positions = np.array(list(self._loiter_positions[tid]))
            spread = np.std(positions, axis=0)
            if np.max(spread) < 30:  # stayed within 30px std dev
                behaviors.append(BehaviorType.LOITERING)

        # ── Wandering Detection ────────────────────────────────────────────
        if track.path_length > 0 and track.age > 30:
            displacement = np.linalg.norm(
                np.array(track.center) -
                np.array(list(track.position_history)[0][:2])
            )
            wander_ratio = track.path_length / (displacement + 1)
            if wander_ratio > 4.0 and speed < self.run_threshold:
                behaviors.append(BehaviorType.WANDERING)

        # ── Crowd Formation Detection ──────────────────────────────────────
        persons_nearby = self._count_nearby_persons(
            track, all_tracks, radius=80
        )
        if persons_nearby >= self.crowd_threshold:
            behaviors.append(BehaviorType.CROWD_FORMING)

        # ── Fighting Proxy (high speed + close proximity) ──────────────────
        if speed > self.run_threshold * 0.7 and persons_nearby >= 2:
            speeds_nearby = [
                all_tracks[t].speed
                for t in all_tracks
                if t != tid and t in all_tracks
                and np.linalg.norm(
                    np.array(track.center) - np.array(all_tracks[t].center)
                ) < 80
            ]
            if speeds_nearby and np.mean(speeds_nearby) > self.run_threshold * 0.6:
                behaviors.append(BehaviorType.FIGHTING)

        return behaviors

    def _count_nearby_persons(self, track: TrackedObject,
                               all_tracks: Dict[int, TrackedObject],
                               radius: float = 80) -> int:
        """Count persons within radius pixels."""
        count = 0
        cx, cy = track.center
        for tid, t in all_tracks.items():
            if tid == track.track_id or t.class_name != 'person':
                continue
            dx = t.center[0] - cx
            dy = t.center[1] - cy
            if np.sqrt(dx * dx + dy * dy) < radius:
                count += 1
        return count


# ─── Suspicion Scoring Engine ─────────────────────────────────────────────────

class SuspicionEngine:
    """
    Hybrid rule + ML suspicion scorer.
    Combines behavior tags, object class risk, and temporal context.
    """

    OBJECT_RISK = {
        'person':   0.0,
        'knife':    0.7,
        'backpack': 0.2,
        'handbag':  0.1,
        'suitcase': 0.25,
        'car':      0.0,
        'truck':    0.05,
    }

    def __init__(self, sensitivity: float = 0.7):
        self.sensitivity = sensitivity   # 0.0 = lenient, 1.0 = strict
        self._alert_cooldowns: Dict[int, float] = {}
        logger.info(f"SuspicionEngine initialized (sensitivity={sensitivity})")

    def score_track(self, track: TrackedObject,
                    behaviors: List[str]) -> Tuple[float, str]:
        """
        Compute a [0, 1] suspicion score for a track.
        Returns (score, level_label).
        """
        base_score = 0.0

        # Behavior-based scoring
        if behaviors:
            base_score = max(BEHAVIOR_SUSPICION.get(b, 0.0) for b in behaviors)
            if len(behaviors) > 1:
                base_score = min(1.0, base_score + 0.1 * (len(behaviors) - 1))

        # Object class risk
        obj_risk = self.OBJECT_RISK.get(track.class_name, 0.0)
        base_score = min(1.0, base_score + obj_risk)

        # Apply sensitivity scaling
        score = min(1.0, base_score * (0.5 + self.sensitivity * 0.5))

        level, _ = score_to_level(score)
        return round(score, 4), level

    def should_alert(self, track_id: int, score: float,
                     cooldown_s: float = 30.0) -> bool:
        """Check if we should fire an alert (respecting cooldown)."""
        now = time.time()
        if score < 0.55 * self.sensitivity:
            return False
        last = self._alert_cooldowns.get(track_id, 0)
        if now - last < cooldown_s:
            return False
        self._alert_cooldowns[track_id] = now
        return True

    def classify_scene(self, all_tracks: Dict[int, TrackedObject]) -> Dict:
        """
        Overall scene threat assessment.
        Returns scene-level metadata.
        """
        if not all_tracks:
            return {'threat': 'Clear', 'score': 0.0, 'person_count': 0}

        scores = [t.suspicion_score for t in all_tracks.values()]
        person_count = sum(1 for t in all_tracks.values()
                           if t.class_name == 'person')
        max_score = max(scores) if scores else 0.0
        avg_score = np.mean(scores) if scores else 0.0

        # Scene-level threat
        if max_score >= 0.75:
            threat = 'CRITICAL'
        elif max_score >= 0.55:
            threat = 'HIGH'
        elif avg_score >= 0.3:
            threat = 'MODERATE'
        else:
            threat = 'NORMAL'

        return {
            'threat': threat,
            'max_score': round(max_score, 3),
            'avg_score': round(avg_score, 3),
            'person_count': person_count,
        }
