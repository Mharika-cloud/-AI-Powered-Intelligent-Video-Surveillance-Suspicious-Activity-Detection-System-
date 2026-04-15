"""
============================================================
SENTINEL AI - Alert & Response System
============================================================
Multi-channel alert dispatch: visual, audio, email, SMS.
Auto-recording trigger on suspicious events.
"""

import os
import time
import threading
import base64
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Callable
from dataclasses import dataclass, field
from loguru import logger

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import numpy as np
    NP_AVAILABLE = True
except ImportError:
    NP_AVAILABLE = False


# ─── Alert Data Structure ─────────────────────────────────────────────────────

@dataclass
class Alert:
    """Represents a triggered surveillance alert."""
    alert_id: int
    timestamp: str
    camera_id: str
    alert_type: str
    severity: str           # LOW / MEDIUM / HIGH / CRITICAL
    description: str
    track_ids: List[int] = field(default_factory=list)
    snapshot_path: Optional[str] = None
    recording_path: Optional[str] = None
    acknowledged: bool = False

    @property
    def severity_color(self) -> str:
        return {
            'LOW':      '#00c864',
            'MEDIUM':   '#ff9500',
            'HIGH':     '#ff3b30',
            'CRITICAL': '#bf00ff',
        }.get(self.severity, '#888888')

    @property
    def severity_emoji(self) -> str:
        return {
            'LOW':      '🟢',
            'MEDIUM':   '🟡',
            'HIGH':     '🔴',
            'CRITICAL': '🚨',
        }.get(self.severity, '⚪')


# ─── Video Recorder ───────────────────────────────────────────────────────────

class EventRecorder:
    """Records video clips around alert events."""

    def __init__(self, output_dir: str = "recordings", fps: float = 15.0,
                 pre_buffer_s: float = 3.0, post_event_s: float = 10.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.pre_buffer = int(pre_buffer_s * fps)
        self.post_frames = int(post_event_s * fps)

        self._frame_buffer = []
        self._max_buffer = self.pre_buffer + 600  # 3s pre + 40s max
        self._writer: Optional[object] = None
        self._recording = False
        self._frames_remaining = 0
        self._current_path: Optional[str] = None

    def push_frame(self, frame):
        """Add frame to rolling buffer (always called)."""
        if NP_AVAILABLE and frame is not None:
            self._frame_buffer.append(frame.copy() if hasattr(frame, 'copy') else frame)
            if len(self._frame_buffer) > self._max_buffer:
                self._frame_buffer.pop(0)

        # If recording, write frames
        if self._recording and self._writer is not None and CV2_AVAILABLE:
            self._writer.write(frame)
            self._frames_remaining -= 1
            if self._frames_remaining <= 0:
                self.stop_recording()

    def start_recording(self, trigger_event: str = "alert") -> Optional[str]:
        """Begin recording with pre-buffered frames included."""
        if self._recording:
            return self._current_path

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"event_{trigger_event}_{ts}.mp4"
        path = str(self.output_dir / filename)

        if CV2_AVAILABLE and self._frame_buffer:
            h, w = self._frame_buffer[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._writer = cv2.VideoWriter(path, fourcc, self.fps, (w, h))

            # Write pre-buffer frames
            for f in self._frame_buffer[-self.pre_buffer:]:
                self._writer.write(f)

        self._recording = True
        self._frames_remaining = self.post_frames
        self._current_path = path
        logger.info(f"Recording started: {filename}")
        return path

    def stop_recording(self):
        """Finalize and close video recording."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._recording = False
        logger.info(f"Recording saved: {self._current_path}")

    @property
    def is_recording(self) -> bool:
        return self._recording


# ─── Snapshot Manager ─────────────────────────────────────────────────────────

class SnapshotManager:
    """Captures and stores alert snapshots."""

    def __init__(self, output_dir: str = "logs/snapshots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def capture(self, frame, event_type: str = "alert",
                camera_id: str = "CAM-01") -> Optional[str]:
        """Save a frame as a JPEG snapshot. Returns file path."""
        if frame is None or not CV2_AVAILABLE:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"snap_{camera_id}_{event_type}_{ts}.jpg"
        path = str(self.output_dir / filename)
        try:
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return path
        except Exception as e:
            logger.error(f"Snapshot failed: {e}")
            return None

    def get_snapshots(self, limit: int = 20) -> List[str]:
        """List recent snapshots."""
        snaps = sorted(self.output_dir.glob("*.jpg"), reverse=True)
        return [str(s) for s in snaps[:limit]]


# ─── Alert Manager ────────────────────────────────────────────────────────────

class AlertManager:
    """
    Central alert dispatcher. Handles all alert channels
    and maintains alert history.
    """

    def __init__(self, config: Dict = None, db=None):
        self.config = config or {}
        self.db = db
        self.recorder = EventRecorder()
        self.snapshot_mgr = SnapshotManager()

        self.alert_history: List[Alert] = []
        self._alert_id_counter = 0
        self._callbacks: List[Callable] = []
        self._active_audio_alert = False

        logger.info("AlertManager initialized")

    def register_callback(self, fn: Callable):
        """Register a function to call when an alert fires."""
        self._callbacks.append(fn)

    def trigger(self, camera_id: str, alert_type: str, severity: str,
                description: str, track_ids: List[int],
                frame=None, auto_record: bool = True) -> Alert:
        """
        Fire an alert across all configured channels.
        Returns the Alert object.
        """
        self._alert_id_counter += 1

        # Snapshot
        snapshot_path = self.snapshot_mgr.capture(
            frame, alert_type.replace(" ", "_"), camera_id
        ) if frame is not None else None

        # Recording
        recording_path = None
        if auto_record and self.config.get('auto_record_on_alert', True):
            recording_path = self.recorder.start_recording(alert_type)

        alert = Alert(
            alert_id=self._alert_id_counter,
            timestamp=datetime.now().isoformat(),
            camera_id=camera_id,
            alert_type=alert_type,
            severity=severity,
            description=description,
            track_ids=track_ids,
            snapshot_path=snapshot_path,
            recording_path=recording_path,
        )

        self.alert_history.append(alert)
        # Keep last 500 in memory
        if len(self.alert_history) > 500:
            self.alert_history.pop(0)

        # Log to database
        if self.db:
            self.db.log_alert(
                camera_id, alert_type, severity, description,
                track_ids, snapshot_path, recording_path
            )

        # Dispatch channels
        self._dispatch_visual(alert)
        if self.config.get('audio', True):
            self._dispatch_audio(severity)
        if self.config.get('email', False):
            threading.Thread(
                target=self._dispatch_email, args=(alert,), daemon=True
            ).start()

        # Callbacks
        for fn in self._callbacks:
            try:
                fn(alert)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")

        logger.warning(
            f"🚨 ALERT [{severity}] {alert_type} — {description} "
            f"(tracks: {track_ids})"
        )
        return alert

    def _dispatch_visual(self, alert: Alert):
        """Visual alert logging (Streamlit UI picks this up via state)."""
        pass  # Streamlit reads from alert_history

    def _dispatch_audio(self, severity: str):
        """Trigger audio beep alert in background thread."""
        if self._active_audio_alert:
            return
        self._active_audio_alert = True

        def _beep():
            try:
                # Generate beep via system bell or audio library
                n_beeps = {'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 5}.get(severity, 1)
                for _ in range(n_beeps):
                    print('\a', end='', flush=True)
                    time.sleep(0.3)
            finally:
                self._active_audio_alert = False

        threading.Thread(target=_beep, daemon=True).start()

    def _dispatch_email(self, alert: Alert):
        """Send email notification (requires sendgrid/smtp configured)."""
        try:
            # Placeholder: implement with SendGrid or smtplib
            logger.info(f"Email alert would be sent: {alert.alert_type}")
        except Exception as e:
            logger.error(f"Email dispatch failed: {e}")

    def _dispatch_sms(self, alert: Alert):
        """Send SMS notification (requires Twilio configured)."""
        try:
            # Placeholder: implement with Twilio
            logger.info(f"SMS alert would be sent: {alert.alert_type}")
        except Exception as e:
            logger.error(f"SMS dispatch failed: {e}")

    def get_recent_alerts(self, n: int = 10,
                          severity_filter: Optional[str] = None) -> List[Alert]:
        """Return most recent alerts, optionally filtered by severity."""
        history = self.alert_history[-n * 3:]  # over-fetch then filter
        if severity_filter:
            history = [a for a in history if a.severity == severity_filter]
        return list(reversed(history))[-n:]

    def acknowledge(self, alert_id: int):
        """Mark an alert as acknowledged."""
        for a in self.alert_history:
            if a.alert_id == alert_id:
                a.acknowledged = True
                if self.db:
                    self.db.acknowledge_alert(alert_id)
                break

    def push_frame(self, frame):
        """Forward frame to the recorder buffer."""
        self.recorder.push_frame(frame)

    @property
    def unacknowledged_count(self) -> int:
        return sum(1 for a in self.alert_history if not a.acknowledged)

    @property
    def alert_counts_by_severity(self) -> Dict[str, int]:
        counts = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0, 'CRITICAL': 0}
        for a in self.alert_history:
            counts[a.severity] = counts.get(a.severity, 0) + 1
        return counts
