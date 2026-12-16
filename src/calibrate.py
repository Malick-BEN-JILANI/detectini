"""Calibration de la scène (une fois par position de caméra), à la souris sur une image de la vidéo.

    python -m src.calibrate data\\raw\\scenarios\\scenario.mov            # distance de référence 3 m
    python -m src.calibrate data\\raw\\scenarios\\scenario.mov --metres 2.5

Trois étapes (Entrée pour valider chaque étape, clic droit = annuler le dernier point) :
  1. ZONE INTERDITE : cliquer les coins du polygone
  2. LIGNE DE PASSAGE (porte) : 2 clics — sert au comptage des entrées / sorties
  3. DISTANCE DE RÉFÉRENCE : 2 clics sur les marques au sol — convertit les pixels en mètres

Sauvegarde data/raw/scenarios/<video>_scene.json en coordonnées normalisées (0–1), avec l'instant de
l'image de référence (ref_t) : si la caméra bouge, analyze_scene recale chaque image sur celle-ci.
Limite : un seul facteur pixels -> mètres est une approximation (perspective, objectif grand-angle) ;
il est exact près de la distance de référence et approximatif loin d'elle.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def scene_path(video: Path) -> Path:
    """Calibration propre à chaque vidéo : data/raw/scenarios/<video>_scene.json."""
    return video.with_name(f"{video.stem}_scene.json")


def prepare(frame):
    """Même redimensionnement que l'analyse (extract.extract_video)."""
    if frame.shape[1] > 1280:
        frame = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
    return frame


def click_points(frame, title, n_max=None, closed=False, color=(0, 0, 255)):
    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and (n_max is None or len(pts) < n_max):
            pts.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        view = frame.copy()
        if len(pts) >= 2:
            cv2.polylines(view, [np.array(pts, np.int32)], closed and len(pts) >= 3, color, 2)
        for p in pts:
            cv2.circle(view, tuple(p), 5, color, -1)
        cv2.putText(view, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(view, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(title, view)
        key = cv2.waitKey(20) & 0xFF
        need = 3 if closed else (n_max or 2)
        if key == 13 and len(pts) >= need:
            cv2.destroyWindow(title)
            return pts
        if key == 27:
            raise SystemExit("Calibration annulée.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--metres", type=float, default=3.0, help="longueur réelle de la distance de référence")
    ap.add_argument("--t", type=float, default=None, help="instant (s) de l'image utilisée (défaut : milieu)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.t * fps) if args.t is not None else int(n / 2))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Image illisible.")
    frame = prepare(frame)
    h, w = frame.shape[:2]

    zone = click_points(frame, "1/3 ZONE INTERDITE : cliquer les coins puis Entree", closed=True)
    line = click_points(frame, "2/3 LIGNE DE PASSAGE (porte) : 2 clics puis Entree", n_max=2, color=(255, 0, 255))
    ref = click_points(frame, f"3/3 REFERENCE {args.metres} m au sol : 2 clics puis Entree", n_max=2, color=(0, 200, 0))

    norm = lambda pts: [[round(x / w, 5), round(y / h, 5)] for x, y in pts]  # noqa: E731
    ref_t = args.t if args.t is not None else n / 2 / fps
    scene = {"video": Path(args.video).name, "frame_size": [w, h], "ref_t": round(ref_t, 2),
             "zones": [{"name": "zone_interdite", "polygon": norm(zone)}],
             "line": norm(line), "ref": {"points": norm(ref), "metres": args.metres}}
    # Une calibration par vidéo (chaque salle / position de caméra a la sienne)
    path = scene_path(Path(args.video))
    path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    px = np.linalg.norm(np.subtract(*ref))
    print(f"Scène sauvegardée : {path} (image de référence à {ref_t:.1f} s)\nÉchelle : {px:.0f} px = {args.metres} m  ->  {px / args.metres:.1f} px/m")


if __name__ == "__main__":
    main()
