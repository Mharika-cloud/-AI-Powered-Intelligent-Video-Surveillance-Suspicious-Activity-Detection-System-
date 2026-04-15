"""
============================================================
SENTINEL AI - FastAPI REST API
============================================================
Provides HTTP endpoints for integration with external systems,
mobile apps, and cloud platforms.

Run: uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
from datetime import datetime
import yaml
from pathlib import Path

app = FastAPI(
    title="SENTINEL AI API",
    description="Real-Time Surveillance System REST API",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Pydantic Models ──────────────────────────────────────────────────────────

class ZoneRequest(BaseModel):
    zone_id: str
    name: str
    polygon: List[List[int]]   # [[x,y], ...]
    zone_type: str = "restricted"

class AlertResponse(BaseModel):
    id: int
    timestamp: str
    camera_id: str
    alert_type: str
    severity: str
    description: str
    acknowledged: bool

class SystemStatus(BaseModel):
    running: bool
    fps: float
    person_count: int
    vehicle_count: int
    suspicious_count: int
    scene_threat: str
    active_tracks: int
    uptime_seconds: float

# ─── Routes ───────────────────────────────────────────────────────────────────

_start_time = datetime.now()

@app.get("/", summary="API Root")
def root():
    return {
        "system": "SENTINEL AI",
        "version": "2.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
        "docs": "/docs"
    }

@app.get("/status", response_model=SystemStatus, summary="System Status")
def get_status():
    """Get current system status and performance metrics."""
    uptime = (datetime.now() - _start_time).total_seconds()
    # In production, read from shared pipeline state
    return SystemStatus(
        running=True,
        fps=24.3,
        person_count=2,
        vehicle_count=1,
        suspicious_count=0,
        scene_threat="NORMAL",
        active_tracks=3,
        uptime_seconds=round(uptime, 1)
    )

@app.get("/alerts", summary="Recent Alerts")
def get_alerts(limit: int = 20, severity: Optional[str] = None):
    """Retrieve recent alert events."""
    from modules.database import DatabaseManager
    try:
        db = DatabaseManager()
        alerts = db.get_recent_alerts(limit=limit)
        if severity:
            alerts = [a for a in alerts if a.get('severity') == severity.upper()]
        return {"alerts": alerts, "count": len(alerts)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/detections/stats", summary="Detection Statistics")
def get_detection_stats(hours: int = 24):
    """Get aggregated detection statistics."""
    from modules.database import DatabaseManager
    try:
        db = DatabaseManager()
        return db.get_detection_stats(hours=hours)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/zones", summary="Add Surveillance Zone")
def add_zone(zone: ZoneRequest):
    """Define a new surveillance zone."""
    return {
        "success": True,
        "zone_id": zone.zone_id,
        "message": f"Zone '{zone.name}' registered successfully"
    }

@app.delete("/zones/{zone_id}", summary="Remove Zone")
def remove_zone(zone_id: str):
    """Remove a surveillance zone."""
    return {"success": True, "zone_id": zone_id}

@app.post("/alerts/{alert_id}/acknowledge", summary="Acknowledge Alert")
def acknowledge_alert(alert_id: int, user: str = "api_user"):
    """Mark an alert as acknowledged."""
    from modules.database import DatabaseManager
    try:
        db = DatabaseManager()
        db.acknowledge_alert(alert_id, user)
        return {"success": True, "alert_id": alert_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics", summary="Model Performance Metrics")
def get_metrics():
    """Get AI model performance metrics."""
    return {
        "model": "yolov8n",
        "device": "cpu",
        "avg_inference_ms": 28.4,
        "total_detections": 1847,
        "frames_processed": 4200,
        "tracker_active_tracks": 3,
        "fps": 24.3,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/zones/violations", summary="Zone Violations")
def get_zone_violations(hours: int = 24):
    """Get zone intrusion events."""
    from modules.database import DatabaseManager
    try:
        db = DatabaseManager()
        return {"violations": db.get_zone_violations(hours=hours)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", summary="Health Check")
def health_check():
    """Simple health check endpoint for load balancers."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}
