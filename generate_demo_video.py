"""
============================================================
SENTINEL AI - Demo Video Generator
============================================================
Generates a synthetic surveillance-style demo video for testing
the system without a real camera or footage.

Run: python data/generate_demo_video.py
"""

import numpy as np
import cv2
import math
import random
from pathlib import Path


def draw_person(frame, cx, cy, scale=1.0, color=(80, 220, 120), label=""):
    """Draw a simple stick-figure person."""
    s = int(20 * scale)
    # Head
    cv2.circle(frame, (cx, cy - s * 2), s, color, -1)
    # Body
    cv2.line(frame, (cx, cy - s), (cx, cy + s), color, max(2, int(3 * scale)))
    # Arms
    cv2.line(frame, (cx - s, cy - s // 2), (cx + s, cy - s // 2), color, 2)
    # Legs
    cv2.line(frame, (cx, cy + s), (cx - s, cy + s * 2), color, 2)
    cv2.line(frame, (cx, cy + s), (cx + s, cy + s * 2), color, 2)
    if label:
        cv2.putText(frame, label, (cx - 15, cy - s * 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def generate_demo_video(output_path: str = "data/demo_surveillance.mp4",
                         duration_s: int = 30, fps: int = 20,
                         width: int = 1280, height: int = 720):
    """Generate a synthetic surveillance demo video."""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_s * fps
    rng = random.Random(42)

    # Define persons with initial state
    persons = [
        {'x': 200.0, 'y': 400.0, 'vx': 2.0,  'vy': 0.5,  'color': (80, 220, 120), 'id': 1, 'label': 'P1'},
        {'x': 800.0, 'y': 300.0, 'vx': -1.5, 'vy': 0.8,  'color': (80, 180, 255), 'id': 2, 'label': 'P2'},
        {'x': 500.0, 'y': 500.0, 'vx': 0.5,  'vy': -0.5, 'color': (255, 200, 80), 'id': 3, 'label': 'P3'},
        {'x': 1000.0,'y': 600.0, 'vx': -3.0, 'vy': -1.0, 'color': (200, 80, 255), 'id': 4, 'label': 'P4'},
    ]

    print(f"Generating {duration_s}s demo video at {fps}fps ({total_frames} frames)...")

    for frame_idx in range(total_frames):
        t = frame_idx / fps
        progress = frame_idx / total_frames

        # ── Background ────────────────────────────────────────────────────
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Ground
        cv2.rectangle(frame, (0, height - 80), (width, height), (30, 35, 28), -1)
        # Sky
        sky_color = (int(15 + 10 * progress), int(20 + 15 * progress), int(40 + 20 * progress))
        cv2.rectangle(frame, (0, 0), (width, height - 80), sky_color, -1)

        # Grid lines (floor tiles)
        for x in range(0, width, 80):
            cv2.line(frame, (x, height - 80), (x, height), (40, 45, 35), 1)

        # Restricted zone outline
        cv2.rectangle(frame, (50, 50), (350, 300), (0, 0, 180), 2)
        cv2.putText(frame, "RESTRICTED ZONE", (60, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 180), 1, cv2.LINE_AA)

        # Scenario events
        if frame_idx > total_frames * 0.4 and frame_idx < total_frames * 0.6:
            # Running scenario — speed up person 4
            persons[3]['vx'] = -6.0
            persons[3]['vy'] = -2.0

        if frame_idx > total_frames * 0.7:
            # Loitering — person 1 slows down
            persons[0]['vx'] = 0.2
            persons[0]['vy'] = 0.1

        # ── Update & Draw Persons ─────────────────────────────────────────
        for p in persons:
            # Physics update with noise
            p['x'] += p['vx'] + rng.gauss(0, 0.3)
            p['y'] += p['vy'] + rng.gauss(0, 0.2)

            # Bounce off edges
            margin = 60
            if p['x'] < margin or p['x'] > width - margin:
                p['vx'] *= -1
            if p['y'] < 100 or p['y'] > height - 100:
                p['vy'] *= -1

            p['x'] = max(margin, min(width - margin, p['x']))
            p['y'] = max(100, min(height - 100, p['y']))

            cx, cy = int(p['x']), int(p['y'])
            speed = math.sqrt(p['vx'] ** 2 + p['vy'] ** 2)
            scale = 0.8 + speed * 0.05

            # Shadow
            cv2.ellipse(frame, (cx, cy + int(18 * scale)), (int(15 * scale), 5),
                        0, 0, 360, (15, 18, 12), -1)

            draw_person(frame, cx, cy, scale=scale,
                        color=p['color'], label=p['label'])

            # Speed indicator for running
            if speed > 4:
                cv2.putText(frame, "RUNNING!", (cx - 30, cy - int(50 * scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            # Loiter indicator
            if speed < 0.5 and frame_idx > total_frames * 0.7:
                cv2.putText(frame, "LOITERING", (cx - 35, cy - int(50 * scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)

        # ── HUD Overlay ───────────────────────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 32), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        time_str = f"REC {t:.1f}s | Frame {frame_idx}/{total_frames} | DEMO SURVEILLANCE FEED"
        cv2.putText(frame, time_str, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 80), 1, cv2.LINE_AA)

        # REC indicator
        if frame_idx % 30 < 15:  # blink
            cv2.circle(frame, (width - 20, 16), 7, (0, 0, 220), -1)

        writer.write(frame)

        if frame_idx % (fps * 5) == 0:
            print(f"  Progress: {frame_idx}/{total_frames} frames ({100*frame_idx//total_frames}%)")

    writer.release()
    print(f"\n✅ Demo video saved: {output_path}")
    print(f"   Duration: {duration_s}s | Resolution: {width}x{height} | FPS: {fps}")
    return output_path


if __name__ == '__main__':
    generate_demo_video()
