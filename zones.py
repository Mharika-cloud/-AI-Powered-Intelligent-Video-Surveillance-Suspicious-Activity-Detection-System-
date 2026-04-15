"""
============================================================
SENTINEL AI - Zone Management & Heatmap Generation
============================================================
Restricted area definition, intrusion detection,
movement density heatmaps, and trajectory visualization.
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from loguru import logger

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ─── Zone Definition ──────────────────────────────────────────────────────────

@dataclass
class Zone:
    """Defines a polygonal surveillance zone."""
    zone_id: str
    name: str
    polygon: List[Tuple[int, int]]   # List of (x, y) vertices
    zone_type: str = "restricted"    # restricted | monitor | safe
    color: Tuple[int, int, int] = (0, 0, 255)
    alpha: float = 0.3
    active: bool = True

    # Runtime state
    intruder_ids: set = field(default_factory=set)
    entry_times: Dict[int, float] = field(default_factory=dict)
    violation_count: int = 0

    def contains_point(self, x: float, y: float) -> bool:
        """Check if (x, y) falls inside this polygon zone."""
        if not CV2_AVAILABLE:
            # Simple bounding box fallback
            xs = [p[0] for p in self.polygon]
            ys = [p[1] for p in self.polygon]
            return min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys)

        pt = np.array([[x, y]], dtype=np.float32)
        poly = np.array(self.polygon, dtype=np.float32)
        result = cv2.pointPolygonTest(poly, (float(x), float(y)), False)
        return result >= 0

    def contains_center(self, center: Tuple[float, float]) -> bool:
        return self.contains_point(*center)

    @property
    def np_polygon(self) -> np.ndarray:
        return np.array(self.polygon, dtype=np.int32)

    @classmethod
    def from_rect(cls, zone_id: str, name: str, x1: int, y1: int,
                  x2: int, y2: int, **kwargs) -> 'Zone':
        """Create a rectangular zone."""
        return cls(
            zone_id=zone_id, name=name,
            polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
            **kwargs
        )


# ─── Zone Manager ─────────────────────────────────────────────────────────────

class ZoneManager:
    """Manages all surveillance zones and detects intrusions."""

    ZONE_COLORS = {
        'restricted': (0, 0, 220),
        'monitor':    (0, 165, 255),
        'safe':       (0, 200, 80),
    }

    def __init__(self):
        self.zones: Dict[str, Zone] = {}
        self._violation_callbacks: List = []
        logger.info("ZoneManager initialized")

    def add_zone(self, zone: Zone):
        """Register a surveillance zone."""
        zone.color = self.ZONE_COLORS.get(zone.zone_type, (180, 180, 180))
        self.zones[zone.zone_id] = zone
        logger.info(f"Zone added: {zone.name} [{zone.zone_type}]")

    def remove_zone(self, zone_id: str):
        """Remove a zone by ID."""
        if zone_id in self.zones:
            del self.zones[zone_id]

    def add_default_zones(self, frame_width: int, frame_height: int):
        """Add demo zones for testing."""
        self.add_zone(Zone.from_rect(
            'ZONE-A', 'Main Entrance',
            x1=0, y1=0, x2=frame_width // 3, y2=frame_height // 2,
            zone_type='restricted'
        ))
        self.add_zone(Zone.from_rect(
            'ZONE-B', 'Monitor Area',
            x1=frame_width // 3, y1=0,
            x2=2 * frame_width // 3, y2=frame_height,
            zone_type='monitor'
        ))

    def check_intrusions(self, tracks: Dict,
                         frame_number: int) -> List[Dict]:
        """
        Check all tracks against all zones.
        Returns list of intrusion events.
        """
        events = []
        now = time.time()

        for zone in self.zones.values():
            if not zone.active or zone.zone_type != 'restricted':
                continue

            current_intruders = set()
            for tid, track in tracks.items():
                if zone.contains_center(track.center):
                    current_intruders.add(tid)

                    # New intruder entering zone
                    if tid not in zone.intruder_ids:
                        zone.entry_times[tid] = now
                        zone.violation_count += 1
                        events.append({
                            'zone_id': zone.zone_id,
                            'zone_name': zone.name,
                            'track_id': tid,
                            'class_name': track.class_name,
                            'duration': 0.0,
                            'type': 'entry',
                        })
                    else:
                        # Ongoing intrusion - track duration
                        duration = now - zone.entry_times.get(tid, now)
                        if duration > 5:  # Report after 5 seconds
                            events.append({
                                'zone_id': zone.zone_id,
                                'zone_name': zone.name,
                                'track_id': tid,
                                'class_name': track.class_name,
                                'duration': round(duration, 1),
                                'type': 'ongoing',
                            })

            # Clean up exited intruders
            zone.intruder_ids = current_intruders

        return events

    def draw_zones(self, frame: np.ndarray, alpha: float = 0.25) -> np.ndarray:
        """Overlay zone polygons on the frame."""
        if not CV2_AVAILABLE:
            return frame

        overlay = frame.copy()
        for zone in self.zones.values():
            if not zone.active:
                continue
            pts = zone.np_polygon.reshape((-1, 1, 2))

            # Fill with semi-transparent color
            cv2.fillPoly(overlay, [pts], zone.color)

            # Draw border
            border_color = tuple(min(255, c + 60) for c in zone.color)
            cv2.polylines(frame, [pts], True, border_color, 2)

            # Label
            cx = int(np.mean([p[0] for p in zone.polygon]))
            cy = int(np.mean([p[1] for p in zone.polygon]))
            intruder_text = f"⚠ {len(zone.intruder_ids)}" if zone.intruder_ids else ""
            label = f"{zone.name} {intruder_text}"
            cv2.putText(frame, label, (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return frame


# ─── Heatmap Generator ────────────────────────────────────────────────────────

class HeatmapGenerator:
    """
    Generates movement density heatmaps from position history.
    Uses Gaussian kernel accumulation for smooth density estimation.
    """

    def __init__(self, frame_width: int = 1280, frame_height: int = 720,
                 resolution: int = 50, decay: float = 0.995):
        self.width = frame_width
        self.height = frame_height
        self.resolution = resolution
        self.decay = decay

        self.accumulator = np.zeros((frame_height, frame_width), dtype=np.float32)
        self._colormap = None
        logger.info(f"HeatmapGenerator: {frame_width}x{frame_height}")

    def update(self, positions: List[Tuple[float, float]], weight: float = 1.0):
        """Add new positions to the heatmap accumulator."""
        # Decay existing heat
        self.accumulator *= self.decay

        # Splat Gaussian at each position
        sigma = max(self.width, self.height) // self.resolution
        for x, y in positions:
            xi, yi = int(np.clip(x, 0, self.width - 1)), int(np.clip(y, 0, self.height - 1))
            self._add_gaussian(xi, yi, sigma, weight)

    def _add_gaussian(self, cx: int, cy: int, sigma: int, weight: float):
        """Add a 2D Gaussian blob at (cx, cy)."""
        r = 3 * sigma
        x0, x1 = max(0, cx - r), min(self.width, cx + r)
        y0, y1 = max(0, cy - r), min(self.height, cy + r)

        xs = np.arange(x0, x1) - cx
        ys = np.arange(y0, y1) - cy
        gx = np.exp(-xs ** 2 / (2 * sigma ** 2))
        gy = np.exp(-ys ** 2 / (2 * sigma ** 2))
        blob = np.outer(gy, gx) * weight
        self.accumulator[y0:y1, x0:x1] += blob

    def render(self, frame: Optional[np.ndarray] = None,
               alpha: float = 0.55) -> np.ndarray:
        """
        Render heatmap, optionally overlaid on a frame.
        Returns BGR image.
        """
        if not CV2_AVAILABLE:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Normalize to [0, 255]
        heat = self.accumulator.copy()
        max_val = heat.max()
        if max_val > 0:
            heat = (heat / max_val * 255).astype(np.uint8)
        else:
            heat = heat.astype(np.uint8)

        # Apply INFERNO colormap
        colored = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)

        if frame is not None:
            mask = heat > 10
            result = frame.copy()
            result[mask] = cv2.addWeighted(
                frame, 1 - alpha, colored, alpha, 0
            )[mask]
            return result

        return colored

    def get_density_grid(self) -> np.ndarray:
        """Return normalized density grid for Plotly visualization."""
        h = self.accumulator.copy()
        m = h.max()
        return h / m if m > 0 else h

    def reset(self):
        """Clear heatmap accumulator."""
        self.accumulator = np.zeros((self.height, self.width), dtype=np.float32)

    @property
    def peak_density_location(self) -> Tuple[int, int]:
        """Location with highest activity density."""
        idx = np.unravel_index(np.argmax(self.accumulator), self.accumulator.shape)
        return (int(idx[1]), int(idx[0]))  # (x, y)
