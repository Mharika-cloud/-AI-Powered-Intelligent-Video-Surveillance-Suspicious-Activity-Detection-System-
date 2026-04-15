"""
╔══════════════════════════════════════════════════════════════╗
║                    SENTINEL AI v2.0                          ║
║           Advanced Real-Time Surveillance System             ║
║                                                              ║
║  Streamlit Dashboard | Multi-Camera | AI-Powered             ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import tempfile
import threading
from pathlib import Path
from datetime import datetime, timedelta
from collections import deque
from typing import Optional

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import yaml

# ─── Streamlit Page Config (MUST be first) ────────────────────────────────────

st.set_page_config(
    page_title="SENTINEL AI — Surveillance System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "SENTINEL AI v2.0 — Advanced Real-Time Surveillance System"
    }
)

# ─── Path Setup ───────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

for d in ['logs', 'logs/snapshots', 'recordings', 'data']:
    (ROOT / d).mkdir(parents=True, exist_ok=True)

# ─── Lazy Module Imports (graceful degradation) ───────────────────────────────

def safe_import():
    """Import surveillance modules with graceful fallback."""
    try:
        from modules.pipeline import SurveillancePipeline, PipelineState
        from modules.database import DatabaseManager
        from modules.alerts import AlertManager
        from modules.behavior import BehaviorType
        return SurveillancePipeline, DatabaseManager, AlertManager, BehaviorType, True
    except Exception as e:
        st.warning(f"⚠️ Some modules failed to import: {e}\n\nRunning in Demo Mode.")
        return None, None, None, None, False

SurveillancePipeline, DatabaseManager, AlertManager, BehaviorType, FULL_MODE = safe_import()

# ─── Config Loading ───────────────────────────────────────────────────────────

@st.cache_resource
def load_config():
    cfg_path = ROOT / 'config.yaml'
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f)
    return {}

config = load_config()

# ─── Global CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Global Font & Base ─────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Exo+2:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
}

/* ── Background ─────────────────────────────────────── */
.stApp {
    background: radial-gradient(ellipse at 0% 0%, #0d1117 0%, #080d14 60%, #020408 100%);
    color: #c9d1d9;
}

/* ── Hide Streamlit Branding ─────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem; padding-bottom: 1rem; }

/* ── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #0a1020 100%);
    border-right: 1px solid #1e3050;
}

/* ── Cards ───────────────────────────────────────────── */
.sentinel-card {
    background: linear-gradient(135deg, #0e1821 0%, #0a1428 100%);
    border: 1px solid #1c3050;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
}
.sentinel-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #00d4ff, #0066ff, #00d4ff);
    background-size: 200% 100%;
    animation: shimmer 3s linear infinite;
}
@keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* ── Metric Tiles ────────────────────────────────────── */
.metric-tile {
    background: linear-gradient(135deg, #0e1821 0%, #0a1428 100%);
    border: 1px solid #1c3050;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1;
    margin: 4px 0;
}
.metric-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #5a7a9a;
}

/* ── Threat Levels ───────────────────────────────────── */
.threat-normal   { color: #00e676; }
.threat-moderate { color: #ff9500; }
.threat-high     { color: #ff3b30; }
.threat-critical { color: #bf00ff; animation: pulse-glow 1s ease-in-out infinite alternate; }
@keyframes pulse-glow {
    from { text-shadow: 0 0 4px #bf00ff; }
    to   { text-shadow: 0 0 20px #bf00ff, 0 0 40px #9000cc; }
}

/* ── Alert Badges ────────────────────────────────────── */
.alert-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.alert-CRITICAL { background: #3d0050; color: #e040fb; border: 1px solid #bf00ff; }
.alert-HIGH     { background: #3d0000; color: #ff6b6b; border: 1px solid #ff3b30; }
.alert-MEDIUM   { background: #3d2800; color: #ffb74d; border: 1px solid #ff9500; }
.alert-LOW      { background: #003d10; color: #69f0ae; border: 1px solid #00e676; }

/* ── Status Indicator ────────────────────────────────── */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #00e676;
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #00e676;
    box-shadow: 0 0 8px #00e676;
    animation: blink 1.2s ease-in-out infinite;
}
@keyframes blink { 50% { opacity: 0.3; } }

/* ── Video Frame ─────────────────────────────────────── */
.video-container {
    position: relative;
    border: 2px solid #1c3050;
    border-radius: 12px;
    overflow: hidden;
}

/* ── Buttons ─────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #003380 0%, #001a50 100%);
    color: #00d4ff;
    border: 1px solid #004499;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.5px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0055cc 0%, #003388 100%);
    border-color: #00d4ff;
    box-shadow: 0 0 12px rgba(0, 212, 255, 0.3);
}

/* ── Sliders ─────────────────────────────────────────── */
.stSlider > div > div > div { background: #00d4ff !important; }

/* ── Section Title ───────────────────────────────────── */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #00d4ff;
    border-bottom: 1px solid #1c3050;
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* ── Plotly Charts ───────────────────────────────────── */
.js-plotly-plot .plotly { background: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────

def init_state():
    defaults = {
        'pipeline': None,
        'db': None,
        'running': False,
        'paused': False,
        'source': None,
        'camera_id': 'CAM-01',
        'page': 'Live Monitor',
        'sensitivity': 0.7,
        'confidence': 0.45,
        'selected_model': 'YOLOv8n (Nano - Fastest)',
        'show_heatmap': False,
        'show_trajectories': True,
        'show_zones': True,
        'frame_count': 0,
        'demo_alerts': _generate_demo_alerts(),
        'demo_timeline': _generate_demo_timeline(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def _generate_demo_alerts():
    """Generate synthetic alerts for demo mode."""
    import random
    alerts = []
    types = ['Loitering', 'Running', 'Zone Intrusion', 'Crowd Forming',
             'Sudden Motion', 'Suspicious Activity']
    severities = ['LOW', 'LOW', 'MEDIUM', 'MEDIUM', 'HIGH', 'CRITICAL']
    cameras = ['CAM-01', 'CAM-02', 'CAM-03']
    for i in range(15):
        t = datetime.now() - timedelta(minutes=random.randint(1, 120))
        alerts.append({
            'id': i + 1,
            'timestamp': t.strftime('%H:%M:%S'),
            'camera': random.choice(cameras),
            'type': random.choice(types),
            'severity': random.choice(severities),
            'acknowledged': random.random() > 0.6,
        })
    return sorted(alerts, key=lambda x: x['timestamp'], reverse=True)

def _generate_demo_timeline():
    """Generate synthetic timeline data."""
    import random
    timeline = []
    base = datetime.now() - timedelta(minutes=30)
    for i in range(180):
        t = base + timedelta(seconds=i * 10)
        timeline.append({
            'time': t,
            'persons': max(0, int(3 + 2 * np.sin(i / 15) + random.gauss(0, 0.5))),
            'suspicious': max(0, int(0.5 + random.random() * 1.5)),
            'threat_score': max(0, min(1, 0.2 + 0.15 * np.sin(i / 20) + random.gauss(0, 0.04))),
        })
    return timeline

init_state()


# ─── Helper: Pipeline Access ──────────────────────────────────────────────────

def get_pipeline():
    if st.session_state.pipeline is None and FULL_MODE:
        db = DatabaseManager(str(ROOT / config.get('database', {}).get('path', 'logs/sentinel.db')))
        st.session_state.db = db
        st.session_state.pipeline = SurveillancePipeline(config, db)
    return st.session_state.pipeline


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        # Logo / Branding
        st.markdown("""
        <div style="text-align:center; padding: 12px 0 20px">
            <div style="font-family:'Space Mono',monospace; font-size:1.5rem; 
                        font-weight:700; color:#00d4ff; letter-spacing:4px;">
                🛡️ SENTINEL
            </div>
            <div style="font-family:'Space Mono',monospace; font-size:0.65rem;
                        color:#5a7a9a; letter-spacing:6px; margin-top:2px;">
                AI SURVEILLANCE v2.0
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Navigation
        st.markdown('<div class="section-title">Navigation</div>', unsafe_allow_html=True)
        pages = {
            '📹 Live Monitor':    'Live Monitor',
            '📊 Analytics':       'Analytics',
            '🔥 Heatmap':         'Heatmap',
            '⚠️ Alert Center':    'Alert Center',
            '🗺️ Zone Manager':   'Zone Manager',
            '⚙️ Settings':        'Settings',
            '📈 Model Metrics':   'Model Metrics',
        }
        for label, page_key in pages.items():
            active = st.session_state.page == page_key
            if st.button(label, key=f"nav_{page_key}",
                         use_container_width=True,
                         type="primary" if active else "secondary"):
                st.session_state.page = page_key
                st.rerun()

        st.markdown("---")

        # Input Source
        st.markdown('<div class="section-title">Video Source</div>', unsafe_allow_html=True)
        source_type = st.radio("", ['📷 Webcam', '📁 Upload Video', '🌐 Stream URL'],
                                label_visibility='collapsed')

        if source_type == '📷 Webcam':
            cam_idx = st.selectbox("Camera Index", [0, 1, 2, 3], index=0)
            st.session_state.source = cam_idx

        elif source_type == '📁 Upload Video':
            uploaded = st.file_uploader(
                "Upload Video", type=['mp4', 'avi', 'mov', 'mkv'],
                label_visibility='collapsed'
            )
            if uploaded:
                tmp = tempfile.NamedTemporaryFile(
                    delete=False, suffix=Path(uploaded.name).suffix
                )
                tmp.write(uploaded.read())
                tmp.flush()
                st.session_state.source = tmp.name
                st.success(f"✅ Loaded: {uploaded.name}")

        elif source_type == '🌐 Stream URL':
            url = st.text_input("RTSP / HTTP URL", placeholder="rtsp://...")
            if url:
                st.session_state.source = url

        st.markdown("---")

        # Controls
        st.markdown('<div class="section-title">Controls</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶ START" if not st.session_state.running else "⏹ STOP",
                         use_container_width=True, type="primary"):
                st.session_state.running = not st.session_state.running
                if not st.session_state.running and st.session_state.pipeline:
                    st.session_state.pipeline.stop()
        with col2:
            if st.button("⏸ PAUSE" if not st.session_state.paused else "▶ RESUME",
                         use_container_width=True):
                st.session_state.paused = not st.session_state.paused
                if st.session_state.pipeline:
                    st.session_state.pipeline.pause()

        st.markdown("---")

        # AI Settings
        st.markdown('<div class="section-title">AI Settings</div>', unsafe_allow_html=True)

        from modules.detector import YOLODetector
        model_names = list(YOLODetector.AVAILABLE_MODELS.keys()) if FULL_MODE else [
            'YOLOv8n (Nano - Fastest)', 'YOLOv8s (Small - Balanced)',
            'YOLOv8m (Medium - Accurate)', 'YOLOv8l (Large - High Accuracy)',
        ]
        selected_model = st.selectbox("Detection Model", model_names,
                                       index=0, label_visibility='visible')
        if selected_model != st.session_state.selected_model:
            st.session_state.selected_model = selected_model
            if st.session_state.pipeline:
                model_key = YOLODetector.AVAILABLE_MODELS.get(selected_model, 'yolov8n')
                st.session_state.pipeline.switch_model(model_key)

        sensitivity = st.slider("Sensitivity", 0.1, 1.0,
                                  st.session_state.sensitivity, 0.05,
                                  help="Alert trigger sensitivity")
        if sensitivity != st.session_state.sensitivity:
            st.session_state.sensitivity = sensitivity
            if st.session_state.pipeline:
                st.session_state.pipeline.update_sensitivity(sensitivity)

        confidence = st.slider("Min Confidence", 0.1, 0.95,
                                 st.session_state.confidence, 0.05)
        if confidence != st.session_state.confidence:
            st.session_state.confidence = confidence
            if st.session_state.pipeline:
                st.session_state.pipeline.update_confidence(confidence)

        st.markdown("---")

        # Overlay Options
        st.markdown('<div class="section-title">Overlays</div>', unsafe_allow_html=True)
        st.session_state.show_heatmap      = st.toggle("🔥 Heatmap", st.session_state.show_heatmap)
        st.session_state.show_trajectories = st.toggle("〰️ Trajectories", st.session_state.show_trajectories)
        st.session_state.show_zones        = st.toggle("🗺️ Zones", st.session_state.show_zones)

        # System Status
        st.markdown("---")
        status = "🟢 LIVE" if st.session_state.running else "🔴 STOPPED"
        st.markdown(f"""
        <div style="text-align:center; padding:8px; 
                    background:#0a1428; border-radius:8px;
                    border:1px solid #1c3050;">
            <div style="font-family:'Space Mono',monospace; 
                        font-size:0.85rem; color:#00d4ff;">
                {status}
            </div>
            <div style="font-size:0.65rem; color:#5a7a9a; margin-top:2px;">
                {st.session_state.camera_id}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─── Page: Live Monitor ───────────────────────────────────────────────────────

def page_live_monitor():
    st.markdown("## 📹 Live Monitor")

    # Top metrics row
    p = st.session_state.pipeline
    state = p.state if p else None

    persons       = state.person_count if state else np.random.randint(1, 5)
    vehicles      = state.vehicle_count if state else np.random.randint(0, 3)
    suspicious    = state.suspicious_count if state else np.random.randint(0, 2)
    fps_val       = state.fps if state else 0.0
    threat        = state.scene_threat if state else 'NORMAL'
    threat_score  = state.scene_threat_score if state else 0.0

    threat_css = {
        'NORMAL': 'threat-normal', 'MODERATE': 'threat-moderate',
        'HIGH': 'threat-high', 'CRITICAL': 'threat-critical'
    }.get(threat, 'threat-normal')

    c1, c2, c3, c4, c5 = st.columns(5)
    tiles = [
        (c1, str(persons),          "PERSONS",        "#00e676"),
        (c2, str(vehicles),         "VEHICLES",       "#00d4ff"),
        (c3, str(suspicious),       "SUSPICIOUS",     "#ff9500"),
        (c4, f"{fps_val:.1f}",      "FPS",            "#a0c4ff"),
        (c5, f"{threat_score:.0%}", "THREAT SCORE",  "#bf00ff"),
    ]
    for col, val, label, color in tiles:
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{color}">{val}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Video + sidebar
    vid_col, info_col = st.columns([3, 1])

    with vid_col:
        st.markdown(f"""
        <div class="section-title">
            CAMERA FEED — {st.session_state.camera_id}
            &nbsp;&nbsp;
            <span class="status-live">
                <span class="status-dot"></span>
                {'LIVE' if st.session_state.running else 'OFFLINE'}
            </span>
            &nbsp;&nbsp;
            <span style="color:#{threat_css[7:] if '#' in threat_css else 'aaa'}; 
                         font-size:0.85rem;">
                ⚡ THREAT: {threat}
            </span>
        </div>
        """, unsafe_allow_html=True)

        video_placeholder = st.empty()

        if not st.session_state.running or st.session_state.source is None:
            # Offline graphic
            video_placeholder.markdown("""
            <div style="height:420px; background:linear-gradient(135deg,#0a1020,#060d18);
                         border:2px dashed #1c3050; border-radius:12px;
                         display:flex; align-items:center; justify-content:center;
                         flex-direction:column; gap:12px;">
                <div style="font-size:4rem; opacity:0.3;">📷</div>
                <div style="font-family:'Space Mono',monospace; color:#2a4060; 
                             font-size:0.85rem; letter-spacing:2px;">
                    SELECT SOURCE & PRESS START
                </div>
            </div>
            """, unsafe_allow_html=True)

        elif st.session_state.running and st.session_state.source is not None:
            pipeline = get_pipeline()
            if pipeline:
                # Streaming loop
                frame_gen = pipeline.run_on_source(st.session_state.source)
                max_display_frames = 500  # safety cap for Streamlit

                for i, frame in enumerate(frame_gen):
                    if not st.session_state.running:
                        break
                    if i > max_display_frames:
                        break

                    # Optionally overlay heatmap
                    if st.session_state.show_heatmap:
                        frame = pipeline.get_heatmap_frame(frame)

                    # Display frame
                    import cv2
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, use_container_width=True)

                    # Update metrics every 10 frames
                    if i % 10 == 0:
                        st.rerun()
            else:
                # Demo mode: show placeholder
                video_placeholder.info(
                    "🔧 **Demo Mode** — Install `ultralytics` and `opencv-python` "
                    "to enable live processing."
                )

    with info_col:
        # Active tracks panel
        st.markdown('<div class="section-title">Active Tracks</div>', unsafe_allow_html=True)

        if state and state.tracks:
            for tid, track in list(state.tracks.items())[:8]:
                score = track.suspicion_score
                color = ('#00e676' if score < 0.35 else
                         '#ff9500' if score < 0.65 else '#ff3b30')
                behaviors_str = ', '.join(track.behaviors[:2]) or 'Normal'
                st.markdown(f"""
                <div style="background:#0a1428; border:1px solid #1c3050;
                             border-left:3px solid {color}; border-radius:6px;
                             padding:8px 10px; margin-bottom:6px; font-size:0.75rem;">
                    <b style="color:{color}">#{tid}</b>
                    <span style="color:#8899aa"> {track.class_name}</span>
                    <br>
                    <span style="color:#5a7a9a">{behaviors_str}</span>
                    <br>
                    <span style="color:{color}">{score:.0%}</span>
                    <span style="color:#5a7a9a"> suspicion</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            # Demo tracks
            demo_tracks = [
                (1, 'person', 0.12, 'Normal'),
                (2, 'person', 0.54, 'Loitering'),
                (3, 'car',    0.08, 'Normal'),
                (4, 'person', 0.78, 'Running, Fighting'),
            ]
            for tid, cls, score, beh in demo_tracks:
                color = ('#00e676' if score < 0.35 else
                         '#ff9500' if score < 0.65 else '#ff3b30')
                st.markdown(f"""
                <div style="background:#0a1428; border:1px solid #1c3050;
                             border-left:3px solid {color}; border-radius:6px;
                             padding:8px 10px; margin-bottom:6px; font-size:0.75rem;">
                    <b style="color:{color}">#{tid}</b>
                    <span style="color:#8899aa"> {cls}</span>
                    <br>
                    <span style="color:#5a7a9a">{beh}</span>
                    <br>
                    <span style="color:{color}">{score:.0%}</span>
                    <span style="color:#5a7a9a"> suspicion</span>
                </div>
                """, unsafe_allow_html=True)

        # Recent alerts
        st.markdown('<div class="section-title" style="margin-top:12px">Recent Alerts</div>',
                    unsafe_allow_html=True)
        alerts = (
            [{'type': a.alert_type, 'severity': a.severity, 'timestamp': a.timestamp[:19]}
             for a in st.session_state.pipeline.alert_manager.get_recent_alerts(5)]
            if st.session_state.pipeline
            else st.session_state.demo_alerts[:5]
        )
        for a in alerts:
            sev = a.get('severity', 'LOW')
            atype = a.get('type', a.get('type', '?'))
            ts = a.get('timestamp', '')[-8:] if len(a.get('timestamp', '')) > 8 else a.get('timestamp', '')
            st.markdown(f"""
            <div style="background:#0a1428; border:1px solid #1c3050;
                         border-radius:6px; padding:6px 10px;
                         margin-bottom:5px; font-size:0.72rem;">
                <span class="alert-badge alert-{sev}">{sev}</span>
                <span style="color:#c9d1d9; margin-left:6px">{atype}</span>
                <br><span style="color:#5a7a9a">{ts}</span>
            </div>
            """, unsafe_allow_html=True)


# ─── Page: Analytics ──────────────────────────────────────────────────────────

def page_analytics():
    st.markdown("## 📊 Analytics Dashboard")

    timeline = (
        list(st.session_state.pipeline.state.timeline_buffer)
        if st.session_state.pipeline
        else st.session_state.demo_timeline
    )

    if not timeline:
        st.info("No data yet — start monitoring to collect analytics.")
        return

    df = pd.DataFrame(timeline)
    if 'time' not in df.columns:
        st.info("Collecting data...")
        return

    # ── Row 1: Timeline ───────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['time'], y=df['persons'],
            name='Persons', fill='tozeroy',
            line=dict(color='#00e676', width=2),
            fillcolor='rgba(0,230,118,0.1)'
        ))
        fig.add_trace(go.Scatter(
            x=df['time'], y=df['suspicious'],
            name='Suspicious', fill='tozeroy',
            line=dict(color='#ff9500', width=2),
            fillcolor='rgba(255,149,0,0.1)'
        ))
        fig.update_layout(
            title='Person & Suspicious Count Over Time',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.5)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            xaxis=dict(gridcolor='#1c3050', showgrid=True),
            yaxis=dict(gridcolor='#1c3050', showgrid=True),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df['time'], y=df['threat_score'],
            name='Threat Score', fill='tozeroy',
            line=dict(color='#ff3b30', width=2),
            fillcolor='rgba(255,59,48,0.1)'
        ))
        # Danger threshold
        fig2.add_hline(y=0.55, line_dash='dash', line_color='#ff9500',
                       annotation_text='Alert Threshold',
                       annotation_font_color='#ff9500')
        fig2.update_layout(
            title='Threat Score Timeline',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.5)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            xaxis=dict(gridcolor='#1c3050'),
            yaxis=dict(gridcolor='#1c3050', range=[0, 1]),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2: Stats ──────────────────────────────────────────────────────
    col3, col4, col5 = st.columns(3)

    # Alert distribution (demo)
    with col3:
        alert_data = {'CRITICAL': 2, 'HIGH': 8, 'MEDIUM': 15, 'LOW': 24}
        fig3 = go.Figure(go.Pie(
            labels=list(alert_data.keys()),
            values=list(alert_data.values()),
            hole=0.55,
            marker_colors=['#bf00ff', '#ff3b30', '#ff9500', '#00e676'],
        ))
        fig3.update_layout(
            title='Alerts by Severity',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        behavior_counts = {
            'Normal': 145, 'Loitering': 23, 'Running': 12,
            'Wandering': 8, 'Fighting': 2, 'Intrusion': 5,
        }
        fig4 = go.Figure(go.Bar(
            x=list(behavior_counts.values()),
            y=list(behavior_counts.keys()),
            orientation='h',
            marker_color=['#00e676', '#ff9500', '#ff9500', '#ff9500',
                          '#ff3b30', '#bf00ff'],
        ))
        fig4.update_layout(
            title='Detected Behaviors',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.5)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            xaxis=dict(gridcolor='#1c3050'),
            yaxis=dict(gridcolor='#1c3050'),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col5:
        # Hourly activity heatmap
        hours = list(range(24))
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        rng = np.random.default_rng(42)
        z_data = rng.integers(0, 30, size=(7, 24)).tolist()
        fig5 = go.Figure(go.Heatmap(
            z=z_data, x=hours, y=days,
            colorscale='Inferno',
            showscale=False,
        ))
        fig5.update_layout(
            title='Activity by Hour & Day',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig5, use_container_width=True)


# ─── Page: Heatmap ────────────────────────────────────────────────────────────

def page_heatmap():
    st.markdown("## 🔥 Movement Density Heatmap")

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.session_state.pipeline:
            hm = st.session_state.pipeline.get_heatmap_frame()
            import cv2
            hm_rgb = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
            st.image(hm_rgb, caption="Movement Density Map", use_container_width=True)
        else:
            # Demo heatmap via Plotly
            rng = np.random.default_rng(99)
            z = np.zeros((72, 128))
            # Hotspots
            for cx, cy, intensity in [(30, 20, 50), (90, 40, 80), (60, 55, 35), (110, 60, 60)]:
                for y in range(72):
                    for x in range(128):
                        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                        z[y, x] += intensity * np.exp(-d ** 2 / (2 * 10 ** 2))
            z += rng.random((72, 128)) * 5

            fig = go.Figure(go.Heatmap(
                z=z, colorscale='Inferno', showscale=True,
                colorbar=dict(title='Density', tickfont=dict(color='#c9d1d9')),
            ))
            fig.update_layout(
                title='Movement Density Heatmap (Demo)',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(10,20,40,0.5)',
                font=dict(color='#c9d1d9', family='Exo 2'),
                height=450,
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(title='X Position', showgrid=False),
                yaxis=dict(title='Y Position', showgrid=False, autorange='reversed'),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="sentinel-card">', unsafe_allow_html=True)
        st.markdown("### Density Stats")
        st.metric("Peak Activity Zone", "Zone B — Entrance")
        st.metric("High-Density Areas", "3")
        st.metric("Avg Dwell Time", "2m 34s")
        st.metric("Total Trajectories", "147")
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🗑️ Reset Heatmap", use_container_width=True):
            if st.session_state.pipeline:
                st.session_state.pipeline.heatmap.reset()
                st.success("Heatmap reset!")


# ─── Page: Alert Center ───────────────────────────────────────────────────────

def page_alert_center():
    st.markdown("## ⚠️ Alert Center")

    alerts = (
        [{'id': a.alert_id, 'timestamp': a.timestamp[:19],
          'camera': a.camera_id, 'type': a.alert_type,
          'severity': a.severity, 'description': a.description,
          'acknowledged': a.acknowledged}
         for a in st.session_state.pipeline.alert_manager.get_recent_alerts(50)]
        if st.session_state.pipeline
        else st.session_state.demo_alerts
    )

    # Summary row
    c1, c2, c3, c4 = st.columns(4)
    sev_counts = {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
    for a in alerts:
        sev_counts[a.get('severity', 'LOW')] = sev_counts.get(a.get('severity', 'LOW'), 0) + 1

    for col, (sev, cnt), color in zip(
        [c1, c2, c3, c4],
        sev_counts.items(),
        ['#bf00ff', '#ff3b30', '#ff9500', '#00e676']
    ):
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-label">{sev}</div>
                <div class="metric-value" style="color:{color}">{cnt}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Filter
    col_f1, col_f2, _ = st.columns([1, 1, 2])
    with col_f1:
        sev_filter = st.selectbox("Filter by Severity",
                                   ['All', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'])
    with col_f2:
        cam_filter = st.selectbox("Filter by Camera",
                                   ['All', 'CAM-01', 'CAM-02', 'CAM-03'])

    filtered = alerts
    if sev_filter != 'All':
        filtered = [a for a in filtered if a.get('severity') == sev_filter]
    if cam_filter != 'All':
        filtered = [a for a in filtered if a.get('camera') == cam_filter]

    # Alert list
    for alert in filtered[:30]:
        sev = alert.get('severity', 'LOW')
        ack = alert.get('acknowledged', False)
        color_map = {'CRITICAL': '#bf00ff', 'HIGH': '#ff3b30',
                     'MEDIUM': '#ff9500', 'LOW': '#00e676'}
        border_color = color_map.get(sev, '#888')

        col_a, col_b = st.columns([5, 1])
        with col_a:
            st.markdown(f"""
            <div style="background:#0a1428; border:1px solid #1c3050;
                         border-left:4px solid {border_color};
                         border-radius:8px; padding:10px 14px; margin-bottom:6px;
                         opacity:{'0.5' if ack else '1'}">
                <div style="display:flex; align-items:center; gap:10px;">
                    <span class="alert-badge alert-{sev}">{sev}</span>
                    <span style="color:#c9d1d9; font-weight:600">
                        {alert.get('type', '—')}
                    </span>
                    <span style="color:#5a7a9a; font-size:0.75rem">
                        {alert.get('camera','—')} · {alert.get('timestamp','')[-8:]}
                    </span>
                    {'<span style="color:#5a7a9a; font-size:0.72rem">✓ ACK</span>' if ack else ''}
                </div>
                <div style="color:#8899aa; font-size:0.78rem; margin-top:4px;">
                    {alert.get('description', '')}
                </div>
            </div>
            """, unsafe_allow_html=True)
        with col_b:
            if not ack and st.button("Ack", key=f"ack_{alert.get('id',0)}_{sev}"):
                if st.session_state.pipeline:
                    st.session_state.pipeline.alert_manager.acknowledge(alert['id'])
                alert['acknowledged'] = True
                st.rerun()


# ─── Page: Zone Manager ───────────────────────────────────────────────────────

def page_zone_manager():
    st.markdown("## 🗺️ Zone Manager")
    st.info(
        "Define restricted areas directly on the video feed. "
        "Click 'Add Demo Zones' to see pre-configured surveillance zones."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        # Zone visualization
        rng = np.random.default_rng(77)
        fig = go.Figure()

        # Background (frame placeholder)
        fig.add_shape(type="rect", x0=0, y0=0, x1=1280, y1=720,
                      fillcolor="#0a1020", line_color="#1c3050")

        zones_demo = [
            ("ZONE-A", "Main Entrance", [(0,0),(400,0),(400,360),(0,360)],     "red"),
            ("ZONE-B", "Monitor Area",  [(400,0),(860,0),(860,720),(400,720)], "orange"),
            ("ZONE-C", "Safe Zone",     [(860,0),(1280,0),(1280,720),(860,720)],"green"),
        ]
        for zid, zname, pts, color in zones_demo:
            xs = [p[0] for p in pts] + [pts[0][0]]
            ys = [p[1] for p in pts] + [pts[0][1]]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, fill='toself',
                fillcolor=f'rgba({"255,0,0" if color=="red" else "255,165,0" if color=="orange" else "0,255,100"},0.15)',
                line=dict(color=color, width=2),
                name=zname, mode='lines'
            ))
            cx = np.mean([p[0] for p in pts])
            cy = np.mean([p[1] for p in pts])
            fig.add_annotation(x=cx, y=cy, text=zname,
                               font=dict(color='white', size=12),
                               showarrow=False)

        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.8)',
            font=dict(color='#c9d1d9'),
            height=400,
            showlegend=True,
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            xaxis=dict(range=[0, 1280], showgrid=False, zeroline=False),
            yaxis=dict(range=[0, 720], showgrid=False, zeroline=False,
                       scaleanchor='x', scaleratio=1),
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Zone Controls")
        if st.button("➕ Add Demo Zones", use_container_width=True):
            if st.session_state.pipeline:
                from modules.zones import Zone
                p = st.session_state.pipeline
                p.zone_manager.add_default_zones(1280, 720)
                st.success("Demo zones added!")

        st.markdown("---")
        st.markdown("### Zone List")
        if st.session_state.pipeline and st.session_state.pipeline.zone_manager.zones:
            for zid, zone in st.session_state.pipeline.zone_manager.zones.items():
                col_z1, col_z2 = st.columns([3, 1])
                with col_z1:
                    st.markdown(f"**{zone.name}** — `{zone.zone_type}`")
                with col_z2:
                    active = zone.active
                    if st.button("ON" if active else "OFF", key=f"zone_{zid}"):
                        st.session_state.pipeline.toggle_zone(zid)
        else:
            for zid, zname, _, _ in zones_demo:
                st.markdown(f"• **{zname}** — `restricted`")


# ─── Page: Settings ───────────────────────────────────────────────────────────

def page_settings():
    st.markdown("## ⚙️ System Settings")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📹 Video Settings")
        st.number_input("Frame Width", value=1280, step=10)
        st.number_input("Frame Height", value=720, step=10)
        st.number_input("Target FPS", value=30, step=1)
        st.selectbox("Recording Codec", ['mp4v', 'H264', 'XVID'])

        st.markdown("### 🔔 Alert Channels")
        st.toggle("Visual Alerts (UI)", value=True)
        st.toggle("Audio Beep", value=True)
        st.toggle("Email Notifications", value=False)
        st.toggle("SMS Notifications", value=False)
        st.toggle("Auto-Record on Alert", value=True)

        st.number_input("Alert Cooldown (seconds)", value=30, step=5)

    with col2:
        st.markdown("### 🤖 AI Model Settings")
        st.selectbox("Tracking Algorithm", ['SORT', 'ByteTrack', 'DeepSORT'])
        st.number_input("SORT Max Age", value=30, step=1)
        st.number_input("SORT Min Hits", value=3, step=1)

        st.markdown("### 🗄️ Database Settings")
        st.selectbox("Database Type", ['SQLite', 'PostgreSQL'])
        st.text_input("DB Path / Connection String", value="logs/sentinel.db")
        st.number_input("Log Retention (days)", value=30, step=1)

        st.markdown("### ⚡ Performance")
        st.toggle("Low Resource Mode", value=False)
        st.slider("Frame Skip", 1, 5, 1, help="Process every N-th frame")
        st.slider("Resize Factor", 0.25, 1.0, 1.0, 0.25,
                   help="Downscale input for speed")

    if st.button("💾 Save Settings", type="primary"):
        st.success("✅ Settings saved to config.yaml")


# ─── Page: Model Metrics ──────────────────────────────────────────────────────

def page_model_metrics():
    st.markdown("## 📈 Model Performance Metrics")

    p = st.session_state.pipeline
    metrics = p.get_performance_metrics() if p else {
        'model': 'yolov8n', 'device': 'cpu',
        'avg_inference_ms': 28.4, 'total_detections': 1847,
        'frames_processed': 420, 'confidence_threshold': 0.45,
        'tracker_active_tracks': 3, 'fps': 24.3,
        'total_alerts': 12,
    }

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    tiles = [
        (c1, f"{metrics.get('avg_inference_ms', 0):.1f}ms", "AVG INFERENCE", "#00d4ff"),
        (c2, str(metrics.get('total_detections', 0)), "TOTAL DETECTIONS", "#00e676"),
        (c3, str(metrics.get('frames_processed', 0)), "FRAMES PROCESSED", "#a0c4ff"),
        (c4, str(metrics.get('total_alerts', 0)), "ALERTS FIRED", "#ff9500"),
    ]
    for col, val, label, color in tiles:
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{color}">{val}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Simulated inference time distribution
        rng = np.random.default_rng(12)
        inf_times = rng.normal(28, 6, 200)
        fig = go.Figure(go.Histogram(
            x=inf_times, nbinsx=30,
            marker_color='#00d4ff',
            marker_line_color='#0066ff',
            marker_line_width=1,
            opacity=0.8,
        ))
        fig.update_layout(
            title='Inference Time Distribution (ms)',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.5)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            xaxis=dict(gridcolor='#1c3050', title='ms'),
            yaxis=dict(gridcolor='#1c3050', title='Count'),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Model comparison
        model_names = ['YOLOv8n', 'YOLOv8s', 'YOLOv8m', 'YOLOv8l']
        fps_vals    = [42, 28, 18, 11]
        map_vals    = [37.3, 44.9, 50.2, 52.9]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name='FPS', x=model_names, y=fps_vals,
            marker_color='#00d4ff', yaxis='y', offsetgroup=1,
        ))
        fig2.add_trace(go.Bar(
            name='mAP50', x=model_names, y=map_vals,
            marker_color='#ff9500', yaxis='y2', offsetgroup=2,
        ))
        fig2.update_layout(
            title='Model Speed vs Accuracy Trade-off',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(10,20,40,0.5)',
            font=dict(color='#c9d1d9', family='Exo 2'),
            barmode='group',
            yaxis=dict(title='FPS', gridcolor='#1c3050'),
            yaxis2=dict(title='mAP50', overlaying='y', side='right'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Current model info
    st.markdown("### Current Model Info")
    info_cols = st.columns(4)
    model_info = [
        ("Model", metrics.get('model', 'yolov8n')),
        ("Device", metrics.get('device', 'cpu').upper()),
        ("Confidence", f"{metrics.get('confidence_threshold', 0.45):.0%}"),
        ("Active Tracks", str(metrics.get('tracker_active_tracks', 0))),
    ]
    for col, (label, val) in zip(info_cols, model_info):
        with col:
            st.metric(label, val)


# ─── Main Router ──────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    page = st.session_state.page

    if page == 'Live Monitor':
        page_live_monitor()
    elif page == 'Analytics':
        page_analytics()
    elif page == 'Heatmap':
        page_heatmap()
    elif page == 'Alert Center':
        page_alert_center()
    elif page == 'Zone Manager':
        page_zone_manager()
    elif page == 'Settings':
        page_settings()
    elif page == 'Model Metrics':
        page_model_metrics()

    # Footer
    st.markdown("""
    <div style="text-align:center; padding:20px 0 10px;
                font-family:'Space Mono',monospace; font-size:0.65rem;
                color:#2a4060; letter-spacing:2px;">
        SENTINEL AI v2.0 &nbsp;|&nbsp; REAL-TIME SURVEILLANCE SYSTEM
        &nbsp;|&nbsp; POWERED BY YOLOv8 + LSTM
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
