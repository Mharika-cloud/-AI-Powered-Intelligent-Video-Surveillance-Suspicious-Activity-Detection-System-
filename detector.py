"""
============================================================
SENTINEL AI - Object Detection Module
============================================================
YOLOv8-based multi-class object detection with confidence
scoring, NMS, and model switching support.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from loguru import logger

# Graceful import handling
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed — using mock detector")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Represents a single object detection."""
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    center: Tuple[float, float] = field(init=False)
    area: float = field(init=False)

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) / 2, (y1 + y2) / 2)
        self.area = (x2 - x1) * (y2 - y1)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


# ─── COCO Class Mapping ────────────────────────────────────────────────────────

COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
    4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat',
    24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie',
    28: 'suitcase', 39: 'bottle', 41: 'cup', 42: 'fork',
    43: 'knife', 44: 'spoon', 56: 'chair', 57: 'couch',
    62: 'tv', 63: 'laptop', 64: 'mouse', 67: 'cell phone',
    73: 'book', 76: 'scissors', 79: 'toothbrush',
}

# Classes that warrant higher suspicion attention
SUSPICIOUS_OBJECTS = {'knife', 'scissors', 'backpack', 'handbag', 'suitcase'}
VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
PERSON_CLASS = 'person'


# ─── Mock Detector (fallback when YOLO not available) ─────────────────────────

class MockDetector:
    """Simulates detections for UI testing without GPU/model."""

    def __init__(self):
        self.frame_count = 0
        logger.info("MockDetector initialized — simulating detections")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Generate synthetic detections for demo purposes."""
        self.frame_count += 1
        h, w = frame.shape[:2]
        detections = []

        # Simulate 1-4 persons moving around
        import random
        rng = random.Random(self.frame_count // 5)  # slow variation

        n_persons = rng.randint(1, 4)
        for i in range(n_persons):
            cx = int(w * (0.2 + 0.6 * rng.random()))
            cy = int(h * (0.3 + 0.5 * rng.random()))
            bw, bh = int(w * 0.08), int(h * 0.25)
            x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
            x2, y2 = min(w, cx + bw // 2), min(h, cy + bh // 2)
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                class_id=0,
                class_name='person',
                confidence=round(0.7 + 0.25 * rng.random(), 3),
            ))

        # Occasionally add a suspicious object
        if rng.random() < 0.15:
            cx, cy = rng.randint(100, w - 100), rng.randint(100, h - 100)
            obj = rng.choice(['backpack', 'knife', 'suitcase'])
            detections.append(Detection(
                bbox=(cx - 20, cy - 20, cx + 20, cy + 20),
                class_id=24,
                class_name=obj,
                confidence=round(0.6 + 0.3 * rng.random(), 3),
            ))

        return detections


# ─── YOLOv8 Detector ──────────────────────────────────────────────────────────

class YOLODetector:
    """
    YOLOv8-based real-time object detector.
    Supports model switching, confidence filtering, and class filtering.
    """

    AVAILABLE_MODELS = {
        'YOLOv8n (Nano - Fastest)': 'yolov8n',
        'YOLOv8s (Small - Balanced)': 'yolov8s',
        'YOLOv8m (Medium - Accurate)': 'yolov8m',
        'YOLOv8l (Large - High Accuracy)': 'yolov8l',
        'YOLOv8x (Extra Large - Best)': 'yolov8x',
    }

    def __init__(self, model_name: str = 'yolov8n', device: str = 'cpu',
                 confidence: float = 0.45, nms_threshold: float = 0.4,
                 target_classes: Optional[List[str]] = None):
        self.model_name = model_name
        self.device = device
        self.confidence = confidence
        self.nms_threshold = nms_threshold
        self.target_classes = set(target_classes) if target_classes else None

        self.model = None
        self.inference_times: List[float] = []
        self._total_detections = 0
        self._frames_processed = 0

        if YOLO_AVAILABLE:
            self._load_model(model_name)
        else:
            logger.warning("YOLO unavailable, fallback to MockDetector")
            self._mock = MockDetector()

    def _load_model(self, model_name: str):
        """Load YOLOv8 model with error handling."""
        try:
            logger.info(f"Loading model: {model_name}...")
            self.model = YOLO(f"{model_name}.pt")
            self.model.to(self.device)
            logger.success(f"Model {model_name} loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            self.model = None

    def switch_model(self, model_name: str):
        """Hot-swap the detection model."""
        logger.info(f"Switching to model: {model_name}")
        self._load_model(model_name)
        self.model_name = model_name

    def set_confidence(self, confidence: float):
        """Update confidence threshold dynamically."""
        self.confidence = max(0.1, min(0.99, confidence))

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a frame.
        Returns list of Detection objects.
        """
        if not YOLO_AVAILABLE or self.model is None:
            return self._mock.detect(frame)

        t0 = time.perf_counter()
        try:
            results = self.model.predict(
                frame,
                conf=self.confidence,
                iou=self.nms_threshold,
                device=self.device,
                verbose=False,
            )

            detections = []
            if results and len(results) > 0:
                result = results[0]
                boxes = result.boxes

                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = result.names.get(cls_id, f"class_{cls_id}")
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = box.xyxy[0].tolist()

                        # Filter by target classes if specified
                        if self.target_classes and cls_name not in self.target_classes:
                            continue

                        detections.append(Detection(
                            bbox=(x1, y1, x2, y2),
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=round(conf, 3),
                        ))

            elapsed = (time.perf_counter() - t0) * 1000
            self.inference_times.append(elapsed)
            if len(self.inference_times) > 100:
                self.inference_times.pop(0)

            self._total_detections += len(detections)
            self._frames_processed += 1
            return detections

        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []

    # ─── Frame Annotation ──────────────────────────────────────────────────

    def annotate_frame(self, frame: np.ndarray, detections: List[Detection],
                       show_confidence: bool = True,
                       show_class: bool = True) -> np.ndarray:
        """Draw bounding boxes and labels on the frame."""
        if not CV2_AVAILABLE:
            return frame

        annotated = frame.copy()

        COLOR_MAP = {
            'person':    (0, 255, 128),
            'car':       (255, 200, 0),
            'truck':     (255, 140, 0),
            'bus':       (255, 100, 0),
            'knife':     (0, 0, 255),
            'backpack':  (0, 165, 255),
            'suitcase':  (0, 165, 255),
            'default':   (180, 180, 180),
        }

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = COLOR_MAP.get(det.class_name, COLOR_MAP['default'])

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Build label
            label_parts = []
            if det.track_id is not None:
                label_parts.append(f"#{det.track_id}")
            if show_class:
                label_parts.append(det.class_name)
            if show_confidence:
                label_parts.append(f"{det.confidence:.0%}")
            label = " ".join(label_parts)

            # Draw label background
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        return annotated

    # ─── Performance Metrics ───────────────────────────────────────────────

    @property
    def avg_inference_ms(self) -> float:
        return round(np.mean(self.inference_times) if self.inference_times else 0, 2)

    @property
    def total_detections(self) -> int:
        return self._total_detections

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def get_metrics(self) -> Dict:
        return {
            'model': self.model_name,
            'device': self.device,
            'avg_inference_ms': self.avg_inference_ms,
            'total_detections': self._total_detections,
            'frames_processed': self._frames_processed,
            'confidence_threshold': self.confidence,
        }
