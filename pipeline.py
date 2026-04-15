"""
============================================================
SENTINEL AI - Core Video Processing Pipeline
============================================================
Orchestrates detection → tracking → behavior analysis →
alert dispatch for every incoming frame.
"""

import time
import threading
from collections import deque
from typing import Optional, Dict, Tuple, Generator
from loguru import logger

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from modules.detector import YOLODetector, Detection, SUSPICIOUS_OBJECTS
from modules.tracker import SORTTracker, TrackManager, TrackedObject
from modules.behavior import (RuleBasedBehaviorEngine, SuspicionEngine,
                               score_to_level, BehaviorType)
from modules.zones import ZoneManager, HeatmapGenerator
from modules.alerts import AlertManager


# ─── FPS Counter ──────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, window: int = 30):
        self._times = deque(maxlen=window)

    def tick(self):
        self._times.append(time.perf_counter())

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return round((len(self._times) - 1) / elapsed, 1) if elapsed > 0 else 0.0


# ─── Pipeline State ───────────────────────────────────────────────────────────

class PipelineState:
    """Shared state between pipeline and dashboard."""

    def __init__(self):
        self.running = False
        self.paused = False
        self.frame_number = 0
        self.fps = 0.0
        self.current_frame: Optional[np.ndarray] = None
        self.annotated_frame: Optional[np.ndarray] = None
        self.heatmap_frame: Optional[np.ndarray] = None

        # Detection stats
        self.person_count = 0
        self.vehicle_count = 0
        self.suspicious_count = 0
        self.total_tracks = 0

        # Scene assessment
        self.scene_threat = 'NORMAL'
        self.scene_threat_score = 0.0

        # Active tracks
        self.tracks: Dict[int, TrackedObject] = {}

        # Timeline buffer for graphs
        self.timeline_buffer = deque(maxlen=300)

        # Alert state
        self.latest_alert_type: Optional[str] = None
        self.alert_flash_until: float = 0.0

    @property
    def show_alert_flash(self) -> bool:
        return time.time() < self.alert_flash_until

    def trigger_flash(self, seconds: float = 2.0):
        self.alert_flash_until = time.time() + seconds


# ─── Main Processing Pipeline ─────────────────────────────────────────────────

class SurveillancePipeline:
    """
    End-to-end surveillance processing pipeline.
    Runs in a background thread; dashboard reads from PipelineState.
    """

    def __init__(self, config: Dict, db=None):
        self.config = config
        self.state = PipelineState()

        # Initialize subsystems
        det_cfg = config.get('detection', {})
        self.detector = YOLODetector(
            model_name=det_cfg.get('model', 'yolov8n'),
            device=det_cfg.get('device', 'cpu'),
            confidence=det_cfg.get('confidence_threshold', 0.45),
        )

        trk_cfg = config.get('tracking', {})
        self.tracker = SORTTracker(
            max_age=trk_cfg.get('max_age', 30),
            min_hits=trk_cfg.get('min_hits', 3),
            iou_threshold=trk_cfg.get('iou_threshold', 0.3),
        )
        self.track_manager = TrackManager()

        beh_cfg = config.get('behavior', {})
        video_cfg = config.get('video', {})
        fps_guess = video_cfg.get('default_fps', 30)

        self.behavior_engine = RuleBasedBehaviorEngine(
            fps=fps_guess,
            loitering_threshold_s=beh_cfg.get('loitering_threshold_seconds', 10),
            running_speed_px=beh_cfg.get('running_speed_threshold', 8.0),
            crowd_threshold=beh_cfg.get('crowd_density_threshold', 5),
        )
        self.suspicion_engine = SuspicionEngine(
            sensitivity=beh_cfg.get('anomaly_sensitivity', 0.7)
        )
        self.zone_manager = ZoneManager()
        self.heatmap = HeatmapGenerator(
            frame_width=video_cfg.get('frame_width', 1280),
            frame_height=video_cfg.get('frame_height', 720),
        )
        self.alert_manager = AlertManager(
            config=config.get('alerts', {}), db=db
        )

        self.fps_counter = FPSCounter()
        self._skip_frames = config.get('performance', {}).get('skip_frames', 1)
        self._resize = config.get('performance', {}).get('resize_factor', 1.0)
        self._thread: Optional[threading.Thread] = None

        logger.success("SurveillancePipeline initialized")

    # ─── Video Source ──────────────────────────────────────────────────────

    def _open_source(self, source) -> Optional[object]:
        """Open a video capture source (file path, URL, or webcam index)."""
        if not CV2_AVAILABLE:
            logger.error("OpenCV not available")
            return None
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                logger.error(f"Cannot open video source: {source}")
                return None
            logger.info(f"Video source opened: {source}")
            return cap
        except Exception as e:
            logger.error(f"Error opening source: {e}")
            return None

    # ─── Frame Processing ──────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Full processing pipeline for a single frame."""
        self.state.frame_number += 1
        fn = self.state.frame_number

        # Optionally resize for performance
        if self._resize != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(
                frame, (int(w * self._resize), int(h * self._resize))
            )

        # Skip frames for performance
        if fn % max(1, self._skip_frames) != 0 and self.state.annotated_frame is not None:
            return self.state.annotated_frame

        # ── Detection ─────────────────────────────────────────────────────
        detections = self.detector.detect(frame)

        # ── Tracking ──────────────────────────────────────────────────────
        tracked_detections = self.tracker.update(detections)
        tracks = self.track_manager.update(tracked_detections)

        # ── Behavior Analysis ─────────────────────────────────────────────
        alert_events = []
        for tid, track in tracks.items():
            behaviors = self.behavior_engine.analyze(track, tracks, fn)
            score, level = self.suspicion_engine.score_track(track, behaviors)

            track.behaviors = behaviors
            track.suspicion_score = score
            track.suspicion_level = level

            # Zone intrusion check
            zone_events = self.zone_manager.check_intrusions(tracks, fn)
            for ze in zone_events:
                if ze['track_id'] == tid and ze['type'] == 'entry':
                    behaviors.append(BehaviorType.INTRUSION)
                    score = min(1.0, score + 0.3)
                    level = 'Highly Suspicious'

            # Alert triggering
            if self.suspicion_engine.should_alert(tid, score):
                severity = (
                    'CRITICAL' if score > 0.85 else
                    'HIGH'     if score > 0.65 else
                    'MEDIUM'   if score > 0.45 else 'LOW'
                )
                alert_type = behaviors[0] if behaviors else "Suspicious Activity"
                self.alert_manager.trigger(
                    camera_id='CAM-01',
                    alert_type=alert_type,
                    severity=severity,
                    description=f"Track #{tid} ({track.class_name}): {', '.join(behaviors)}",
                    track_ids=[tid],
                    frame=frame,
                )
                self.state.trigger_flash()
                self.state.latest_alert_type = alert_type

        # ── Update Heatmap ─────────────────────────────────────────────────
        positions = self.track_manager.get_all_positions()
        self.heatmap.update(positions)

        # ── Update State ──────────────────────────────────────────────────
        self.state.tracks = tracks
        self.state.person_count = sum(
            1 for t in tracks.values() if t.class_name == 'person'
        )
        self.state.vehicle_count = sum(
            1 for t in tracks.values()
            if t.class_name in {'car', 'truck', 'bus', 'motorcycle'}
        )
        self.state.suspicious_count = sum(
            1 for t in tracks.values() if t.suspicion_level != 'Normal'
        )
        self.state.total_tracks = len(tracks)

        scene = self.suspicion_engine.classify_scene(tracks)
        self.state.scene_threat = scene['threat']
        self.state.scene_threat_score = scene['max_score']

        # Timeline snapshot
        self.state.timeline_buffer.append({
            'time': time.time(),
            'persons': self.state.person_count,
            'suspicious': self.state.suspicious_count,
            'threat_score': self.state.scene_threat_score,
            'fps': self.state.fps,
        })

        # ── Frame Annotation ──────────────────────────────────────────────
        annotated = self._annotate(frame.copy(), tracked_detections, tracks)

        # Push frame to recorder buffer
        self.alert_manager.push_frame(annotated)

        return annotated

    def _annotate(self, frame: np.ndarray, detections,
                  tracks: Dict) -> np.ndarray:
        """Draw all overlays on the frame."""
        if not CV2_AVAILABLE:
            return frame

        # Draw zones
        frame = self.zone_manager.draw_zones(frame)

        # Draw detections with suspicion coloring
        COLOR_NORMAL     = (0, 220, 80)
        COLOR_SUSPICIOUS = (0, 165, 255)
        COLOR_HIGH       = (0, 0, 255)
        COLOR_CRITICAL   = (180, 0, 255)

        for det in detections:
            if det.track_id is None:
                continue
            track = tracks.get(det.track_id)
            x1, y1, x2, y2 = [int(v) for v in det.bbox]

            if track:
                score = track.suspicion_score
                color = (COLOR_CRITICAL if score > 0.85 else
                         COLOR_HIGH     if score > 0.65 else
                         COLOR_SUSPICIOUS if score > 0.35 else
                         COLOR_NORMAL)
                thickness = 3 if score > 0.55 else 2
            else:
                color, thickness = COLOR_NORMAL, 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label
            tid_str = f"#{det.track_id}" if det.track_id else ""
            label = f"{tid_str} {det.class_name} {det.confidence:.0%}"
            if track and track.behaviors:
                label += f" | {track.behaviors[0]}"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # Draw trajectory
            if track and len(track.position_history) > 2:
                pts = [(int(p[0]), int(p[1]))
                       for p in list(track.position_history)[-20:]]
                for i in range(1, len(pts)):
                    alpha_factor = i / len(pts)
                    c = tuple(int(v * alpha_factor) for v in color)
                    cv2.line(frame, pts[i - 1], pts[i], c, 1)

        # Alert flash border
        if self.state.show_alert_flash:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12)
            cv2.putText(frame, f"⚠ ALERT: {self.state.latest_alert_type}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 255), 3, cv2.LINE_AA)

        # Overlays
        self._draw_hud(frame)
        return frame

    def _draw_hud(self, frame: np.ndarray):
        """Draw HUD stats overlay."""
        h, w = frame.shape[:2]
        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 36), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        threat_colors = {
            'NORMAL':   (0, 200, 80),
            'MODERATE': (0, 165, 255),
            'HIGH':     (0, 80, 255),
            'CRITICAL': (0, 0, 255),
        }
        tc = threat_colors.get(self.state.scene_threat, (200, 200, 200))

        info = (
            f"SENTINEL AI  |  FPS: {self.state.fps:.1f}  |  "
            f"Persons: {self.state.person_count}  |  "
            f"Suspicious: {self.state.suspicious_count}  |  "
            f"Threat: {self.state.scene_threat}"
        )
        cv2.putText(frame, info, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, tc, 1, cv2.LINE_AA)

    # ─── Run Methods ───────────────────────────────────────────────────────

    def run_on_source(self, source) -> Generator:
        """
        Generator that yields annotated frames from a source.
        Suitable for Streamlit's streaming loop.
        """
        cap = self._open_source(source)
        if cap is None:
            return

        self.state.running = True
        SORTTracker.reset_ids()

        try:
            while self.state.running:
                if self.state.paused:
                    time.sleep(0.05)
                    continue

                ret, frame = cap.read()
                if not ret:
                    if hasattr(source, '__int__'):
                        continue  # webcam; keep trying
                    break  # video file ended

                self.state.current_frame = frame
                annotated = self._process_frame(frame)
                self.state.annotated_frame = annotated

                self.fps_counter.tick()
                self.state.fps = self.fps_counter.fps

                yield annotated
        finally:
            cap.release()
            self.state.running = False
            logger.info("Pipeline stopped, source released")

    def run_on_frames(self, frames) -> Generator:
        """Process a list/generator of numpy frames."""
        self.state.running = True
        SORTTracker.reset_ids()
        for frame in frames:
            if not self.state.running:
                break
            annotated = self._process_frame(frame)
            self.state.annotated_frame = annotated
            self.fps_counter.tick()
            self.state.fps = self.fps_counter.fps
            yield annotated
        self.state.running = False

    def stop(self):
        self.state.running = False

    def pause(self):
        self.state.paused = not self.state.paused

    def update_sensitivity(self, sensitivity: float):
        self.suspicion_engine.sensitivity = sensitivity

    def update_confidence(self, confidence: float):
        self.detector.set_confidence(confidence)

    def switch_model(self, model_name: str):
        self.detector.switch_model(model_name)

    def toggle_zone(self, zone_id: str):
        if zone_id in self.zone_manager.zones:
            z = self.zone_manager.zones[zone_id]
            z.active = not z.active

    def get_heatmap_frame(self, base_frame=None) -> np.ndarray:
        return self.heatmap.render(base_frame)

    def get_performance_metrics(self) -> Dict:
        return {
            **self.detector.get_metrics(),
            'tracker_active_tracks': self.tracker.active_track_count,
            'fps': self.state.fps,
            'total_alerts': len(self.alert_manager.alert_history),
            'frames_processed': self.state.frame_number,
        }
