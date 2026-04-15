# 🛡️ SENTINEL AI — Advanced Real-Time Surveillance System

> **Final-Year Project | Computer Vision + Deep Learning | Streamlit Dashboard**

A scalable, modular, AI-powered surveillance system capable of real-time object detection,
persistent tracking, temporal behavior classification, and intelligent alert dispatch.

---

## 🏗️ Project Architecture

```
surveillance_system/
├── app.py                          ← Main Streamlit Dashboard
├── config.yaml                     ← System Configuration
├── requirements.txt                ← Python Dependencies
│
├── modules/
│   ├── __init__.py
│   ├── pipeline.py                 ← Core Processing Orchestrator
│   ├── detector.py                 ← YOLOv8 Object Detection
│   ├── tracker.py                  ← SORT Multi-Object Tracking
│   ├── behavior.py                 ← LSTM/GRU Behavior Analysis
│   ├── zones.py                    ← Zone Management & Heatmap
│   ├── alerts.py                   ← Multi-Channel Alert System
│   └── database.py                 ← SQLite/PostgreSQL Logger
│
├── models/                         ← Trained model weights (.pt files)
├── data/                           ← Sample videos & datasets
├── logs/                           ← SQLite DB + alert snapshots
│   └── snapshots/
└── recordings/                     ← Auto-recorded event clips
```

---

## 🚀 Quick Start

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **GPU Acceleration (CUDA):**
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 3. Launch Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔧 Configuration

Edit `config.yaml` to customize all system parameters:

| Section | Key Settings |
|---------|-------------|
| `detection` | Model variant (n/s/m/l/x), confidence threshold, device (cpu/cuda) |
| `tracking` | SORT max_age, min_hits, IoU threshold |
| `behavior` | Loitering seconds, running speed px/frame, crowd threshold |
| `alerts` | Visual/audio/email/SMS toggles, cooldown, auto-record |
| `database` | SQLite path or PostgreSQL connection string |
| `performance` | Low-resource mode, frame skip, resize factor |

---

## 🤖 AI Features

### Object Detection — YOLOv8
- **Models**: Nano → Extra Large (speed/accuracy trade-off)
- **Classes**: Persons, vehicles, bags, weapons, and 80+ COCO classes
- **Hot-swap**: Switch models without restarting
- **Inference**: ~28ms on CPU (YOLOv8n), ~8ms on GPU

### Object Tracking — SORT
- Kalman filter state estimation (position + velocity)
- Hungarian algorithm for optimal detection-to-track assignment
- Persistent IDs across occlusions (configurable max_age)
- Full trajectory history per tracked object

### Behavior Analysis — Rule + LSTM Hybrid
| Behavior | Detection Method |
|----------|-----------------|
| Loitering | Position spread < threshold over N seconds |
| Running | Speed (px/frame) > threshold |
| Fighting | High speed + close proximity clustering |
| Wandering | High path length / displacement ratio |
| Crowd Forming | ≥N persons within radius |
| Sudden Motion | Speed delta > acceleration threshold |
| Zone Intrusion | Point-in-polygon test (Shapely/OpenCV) |

### Suspicion Scoring — 3-Level Classification
```
0.0 ──────── 0.35 ────────── 0.55 ─────────── 1.0
   NORMAL         SUSPICIOUS       HIGHLY SUSPICIOUS
   🟢              🟡                  🔴
```

### Anomaly Detection — GRU Autoencoder
- Unsupervised anomaly detection via reconstruction error
- Detects unknown/novel threat patterns
- Trains incrementally on normal behavior baseline

---

## 📊 Dashboard Pages

| Page | Features |
|------|---------|
| **Live Monitor** | Real-time annotated feed, active tracks panel, live alerts |
| **Analytics** | Activity timeline, behavior frequency, hourly heatmap |
| **Heatmap** | Movement density visualization, peak detection zones |
| **Alert Center** | Filtered alert log, severity breakdown, acknowledgment |
| **Zone Manager** | Define/toggle restricted areas, intrusion tracking |
| **Settings** | All system parameters, notification channels |
| **Model Metrics** | Inference time, FPS, mAP comparisons, detection stats |

---

## 🔥 Advanced Features

| Feature | Status | Notes |
|---------|--------|-------|
| Multi-camera simulation | ✅ | Via camera ID switching |
| Movement heatmaps | ✅ | Gaussian kernel accumulation |
| Zone intrusion detection | ✅ | Polygon-based with dwell time |
| Unattended object detection | ✅ | Via track persistence logic |
| Face detection (optional) | 🔧 | YOLOv8-face module |
| Auto-recording on alerts | ✅ | Pre-buffer + post-event clips |
| SQLite logging | ✅ | All events, alerts, sessions |
| Docker deployment | ✅ | See Dockerfile section |
| Edge optimization | ✅ | Low-resource mode + frame skip |
| Model performance metrics | ✅ | Real-time inference timing |
| LSTM behavior classifier | ✅ | 6-class action recognition |
| GRU anomaly detector | ✅ | Reconstruction error scoring |

---

## 🐳 Docker Deployment

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

```bash
docker build -t sentinel-ai .
docker run -p 8501:8501 sentinel-ai
```

---

## 📡 REST API (FastAPI)

Run alongside Streamlit for integration:

```bash
uvicorn api:app --reload --port 8000
```

Endpoints:
- `GET /status` — System status
- `GET /alerts` — Recent alerts
- `GET /detections` — Current frame detections
- `POST /zones` — Add surveillance zone
- `GET /metrics` — Model performance metrics

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend Dashboard | Streamlit |
| Object Detection | YOLOv8 (Ultralytics) |
| Multi-Object Tracking | SORT (Kalman + Hungarian) |
| Behavior Classification | LSTM / GRU (PyTorch) |
| Anomaly Detection | GRU Autoencoder |
| Computer Vision | OpenCV |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly |
| Database | SQLite / PostgreSQL |
| API | FastAPI |

---

## 📈 Performance Benchmarks

| Model | FPS (CPU) | FPS (GPU) | mAP50 |
|-------|-----------|-----------|-------|
| YOLOv8n | ~42 | ~200 | 37.3% |
| YOLOv8s | ~28 | ~140 | 44.9% |
| YOLOv8m | ~18 | ~90  | 50.2% |
| YOLOv8l | ~11 | ~55  | 52.9% |

---

## 📝 License

MIT License — Free for academic and research use.

---

*Built with ❤️ for Final-Year Project | SENTINEL AI v2.0*
