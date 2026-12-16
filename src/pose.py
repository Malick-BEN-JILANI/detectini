"""WP1 — Extraction de la pose humaine (33 points) avec MediaPipe PoseLandmarker (API Tasks).

L'API Tasks remplace l'ancienne `mp.solutions.pose` et gère plusieurs personnes (num_poses > 1).
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pose_landmarker_full.task"

# Indices utiles des 33 points MediaPipe
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24

CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


class PoseDetector:
    """Détecte les squelettes image par image (mode VIDEO : suivi temporel entre images)."""

    def __init__(self, num_poses: int = 2, model_path: Path = MODEL_PATH):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[np.ndarray]:
        """Retourne une liste (une entrée par personne) de tableaux (33, 4) : x, y en pixels, z, visibilité."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        people = []
        for landmarks in result.pose_landmarks:
            pts = np.array([[lm.x * w, lm.y * h, lm.z, lm.visibility] for lm in landmarks], dtype=np.float32)
            people.append(pts)
        return people

    def close(self):
        self.landmarker.close()


def hip_center(pts: np.ndarray) -> tuple[float, float]:
    """Centre des hanches (point de référence pour la zone et la cinématique)."""
    c = (pts[LEFT_HIP, :2] + pts[RIGHT_HIP, :2]) / 2
    return float(c[0]), float(c[1])


def bounding_box(pts: np.ndarray, margin: int = 15) -> tuple[int, int, int, int]:
    xs, ys = pts[:, 0], pts[:, 1]
    return int(xs.min()) - margin, int(ys.min()) - margin, int(xs.max()) + margin, int(ys.max()) + margin


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, color=(0, 255, 0)) -> None:
    for a, b in CONNECTIONS:
        if pts[a, 3] > 0.5 and pts[b, 3] > 0.5:
            cv2.line(frame, tuple(pts[a, :2].astype(int)), tuple(pts[b, :2].astype(int)), color, 2)
    for x, y, _, vis in pts:
        if vis > 0.5:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)
