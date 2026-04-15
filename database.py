"""
============================================================
SENTINEL AI - Database Manager
============================================================
Handles all SQLite/PostgreSQL operations for event logging,
analytics, and model performance tracking.
"""

import sqlite3
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any
from loguru import logger


class DatabaseManager:
    """Manages all database operations for the surveillance system."""

    def __init__(self, db_path: str = "logs/sentinel.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
        logger.info(f"Database initialized at {db_path}")

    def _init_database(self):
        """Initialize all database tables."""
        with self._connect() as conn:
            cursor = conn.cursor()

            # Detection Events Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT DEFAULT 'CAM-01',
                    track_id INTEGER,
                    object_class TEXT,
                    confidence REAL,
                    bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
                    suspicion_level TEXT DEFAULT 'Normal',
                    suspicion_score REAL DEFAULT 0.0,
                    behavior_tags TEXT DEFAULT '[]',
                    zone_id TEXT,
                    frame_number INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Alert Events Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT DEFAULT 'CAM-01',
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    description TEXT,
                    track_ids TEXT DEFAULT '[]',
                    snapshot_path TEXT,
                    recording_path TEXT,
                    acknowledged INTEGER DEFAULT 0,
                    acknowledged_by TEXT,
                    acknowledged_at TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Activity Logs Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT DEFAULT 'CAM-01',
                    activity_type TEXT NOT NULL,
                    object_count INTEGER DEFAULT 0,
                    person_count INTEGER DEFAULT 0,
                    vehicle_count INTEGER DEFAULT 0,
                    avg_suspicion_score REAL DEFAULT 0.0,
                    fps REAL DEFAULT 0.0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Model Performance Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    accuracy REAL,
                    precision_score REAL,
                    recall_score REAL,
                    f1_score REAL,
                    avg_inference_time_ms REAL,
                    total_detections INTEGER DEFAULT 0,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Zone Violations Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS zone_violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT DEFAULT 'CAM-01',
                    zone_id TEXT NOT NULL,
                    zone_name TEXT,
                    track_id INTEGER,
                    object_class TEXT,
                    duration_seconds REAL DEFAULT 0.0,
                    snapshot_path TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # System Sessions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    camera_source TEXT,
                    total_frames INTEGER DEFAULT 0,
                    total_detections INTEGER DEFAULT 0,
                    total_alerts INTEGER DEFAULT 0,
                    avg_fps REAL DEFAULT 0.0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()

    def _connect(self):
        """Create database connection."""
        return sqlite3.connect(self.db_path, check_same_thread=False)

    # ─── Insertion Methods ──────────────────────────────────────────────────

    def log_detection(self, camera_id: str, track_id: int, obj_class: str,
                      confidence: float, bbox: tuple, suspicion_level: str,
                      suspicion_score: float, behavior_tags: list,
                      zone_id: Optional[str] = None, frame_number: int = 0):
        """Log a single detection event."""
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO detection_events 
                    (timestamp, camera_id, track_id, object_class, confidence,
                     bbox_x1, bbox_y1, bbox_x2, bbox_y2, suspicion_level,
                     suspicion_score, behavior_tags, zone_id, frame_number)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(), camera_id, track_id, obj_class,
                    confidence, *bbox, suspicion_level, suspicion_score,
                    json.dumps(behavior_tags), zone_id, frame_number
                ))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to log detection: {e}")

    def log_alert(self, camera_id: str, alert_type: str, severity: str,
                  description: str, track_ids: list,
                  snapshot_path: Optional[str] = None,
                  recording_path: Optional[str] = None) -> int:
        """Log an alert event. Returns the alert ID."""
        try:
            with self._connect() as conn:
                cursor = conn.execute("""
                    INSERT INTO alert_events
                    (timestamp, camera_id, alert_type, severity, description,
                     track_ids, snapshot_path, recording_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(), camera_id, alert_type, severity,
                    description, json.dumps(track_ids), snapshot_path, recording_path
                ))
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to log alert: {e}")
            return -1

    def log_activity_snapshot(self, camera_id: str, activity_type: str,
                              object_count: int, person_count: int,
                              vehicle_count: int, avg_suspicion: float, fps: float):
        """Log periodic activity snapshot."""
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO activity_logs
                    (timestamp, camera_id, activity_type, object_count,
                     person_count, vehicle_count, avg_suspicion_score, fps)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(), camera_id, activity_type,
                    object_count, person_count, vehicle_count, avg_suspicion, fps
                ))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to log activity: {e}")

    def log_zone_violation(self, camera_id: str, zone_id: str, zone_name: str,
                           track_id: int, obj_class: str, duration: float,
                           snapshot_path: Optional[str] = None):
        """Log a zone intrusion violation."""
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO zone_violations
                    (timestamp, camera_id, zone_id, zone_name, track_id,
                     object_class, duration_seconds, snapshot_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(), camera_id, zone_id, zone_name,
                    track_id, obj_class, duration, snapshot_path
                ))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to log zone violation: {e}")

    # ─── Query Methods ───────────────────────────────────────────────────────

    def get_recent_alerts(self, limit: int = 20,
                          camera_id: Optional[str] = None) -> List[Dict]:
        """Fetch recent alerts."""
        try:
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                query = "SELECT * FROM alert_events"
                params = []
                if camera_id:
                    query += " WHERE camera_id = ?"
                    params.append(camera_id)
                query += " ORDER BY created_at DESC LIMIT ?"
                params.append(limit)
                rows = conn.execute(query, params).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to fetch alerts: {e}")
            return []

    def get_activity_timeline(self, hours: int = 1) -> List[Dict]:
        """Fetch activity data for the past N hours."""
        try:
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("""
                    SELECT * FROM activity_logs 
                    WHERE timestamp > ? ORDER BY timestamp ASC
                """, (cutoff,)).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to fetch activity timeline: {e}")
            return []

    def get_detection_stats(self, hours: int = 24) -> Dict:
        """Get aggregated detection statistics."""
        try:
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
            with self._connect() as conn:
                stats = {}
                # Count by class
                rows = conn.execute("""
                    SELECT object_class, COUNT(*) as count
                    FROM detection_events WHERE timestamp > ?
                    GROUP BY object_class ORDER BY count DESC
                """, (cutoff,)).fetchall()
                stats['by_class'] = {r[0]: r[1] for r in rows}

                # Count by suspicion level
                rows = conn.execute("""
                    SELECT suspicion_level, COUNT(*) as count
                    FROM detection_events WHERE timestamp > ?
                    GROUP BY suspicion_level
                """, (cutoff,)).fetchall()
                stats['by_suspicion'] = {r[0]: r[1] for r in rows}

                # Total counts
                row = conn.execute("""
                    SELECT COUNT(*) as total, AVG(suspicion_score) as avg_score
                    FROM detection_events WHERE timestamp > ?
                """, (cutoff,)).fetchone()
                stats['total'] = row[0] if row else 0
                stats['avg_suspicion_score'] = round(row[1] or 0, 3)

                return stats
        except Exception as e:
            logger.error(f"Failed to get detection stats: {e}")
            return {}

    def get_alert_count_by_type(self, hours: int = 24) -> Dict:
        """Count alerts grouped by type."""
        try:
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
            with self._connect() as conn:
                rows = conn.execute("""
                    SELECT alert_type, COUNT(*) as count
                    FROM alert_events WHERE timestamp > ?
                    GROUP BY alert_type ORDER BY count DESC
                """, (cutoff,)).fetchall()
                return {r[0]: r[1] for r in rows}
        except Exception as e:
            logger.error(f"Failed to get alert counts: {e}")
            return {}

    def get_zone_violations(self, hours: int = 24) -> List[Dict]:
        """Fetch zone violations."""
        try:
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("""
                    SELECT * FROM zone_violations 
                    WHERE timestamp > ? ORDER BY timestamp DESC
                """, (cutoff,)).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to fetch zone violations: {e}")
            return []

    def acknowledge_alert(self, alert_id: int, user: str = "admin"):
        """Mark an alert as acknowledged."""
        try:
            with self._connect() as conn:
                conn.execute("""
                    UPDATE alert_events
                    SET acknowledged = 1, acknowledged_by = ?, acknowledged_at = ?
                    WHERE id = ?
                """, (user, datetime.now().isoformat(), alert_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to acknowledge alert: {e}")

    def purge_old_records(self, retention_days: int = 30):
        """Delete records older than retention period."""
        cutoff = (datetime.now() - timedelta(days=retention_days)).isoformat()
        tables = ['detection_events', 'alert_events', 'activity_logs',
                  'zone_violations']
        try:
            with self._connect() as conn:
                for table in tables:
                    conn.execute(
                        f"DELETE FROM {table} WHERE created_at < ?", (cutoff,)
                    )
                conn.commit()
                logger.info(f"Purged records older than {retention_days} days")
        except Exception as e:
            logger.error(f"Failed to purge records: {e}")
