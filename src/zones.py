"""WP2 — Zones restreintes : dessin d'un polygone à la souris, sauvegarde JSON, test point-dans-polygone."""
import json
from pathlib import Path

import cv2
import numpy as np


def point_in_polygon(x: float, y: float, polygon: list[list[int]]) -> bool:
    """Algorithme du lancer de rayon (ray casting) : nombre impair d'intersections => à l'intérieur."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def save_zones(zones: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(zones, indent=2, ensure_ascii=False), encoding="utf-8")


def load_zones(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def draw_zones(frame: np.ndarray, zones: list[dict], alert: bool = False) -> None:
    for z in zones:
        pts = np.array(z["polygon"], dtype=np.int32)
        color = (0, 0, 255) if alert else (0, 200, 255)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.polylines(frame, [pts], True, color, 2)
        cv2.putText(frame, z["name"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_zone_interactive(frame: np.ndarray, name: str = "zone_restreinte") -> dict | None:
    """Clic gauche : ajouter un sommet · clic droit : retirer le dernier · Entrée : valider · Échap : annuler."""
    points: list[list[int]] = []
    win = "Dessiner la zone (clic gauche: point, clic droit: annuler, Entree: valider)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        if len(points) >= 2:
            cv2.polylines(view, [np.array(points, np.int32)], len(points) >= 3, (0, 200, 255), 2)
        for p in points:
            cv2.circle(view, tuple(p), 4, (0, 0, 255), -1)
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(points) >= 3:  # Entrée
            cv2.destroyWindow(win)
            return {"name": name, "polygon": points}
        if key == 27:  # Échap
            cv2.destroyWindow(win)
            return None
