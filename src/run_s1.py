"""Semaine 1 (WP1 + WP2) : squelette MediaPipe + zone restreinte + état autorisé / interdit.

Exemples :
    python -m src.run_s1                       # webcam
    python -m src.run_s1 --video data/raw/test.mp4
    python -m src.run_s1 --draw-zone           # (re)dessiner la zone sur la 1re image
    python -m src.run_s1 --video data/raw/test.mp4 --out reports/s1_annotee.mp4

Touches pendant la lecture : q = quitter, z = redessiner la zone.
"""
import argparse
import time
from pathlib import Path

import cv2

from src.pose import PoseDetector, bounding_box, draw_skeleton, hip_center
from src.zones import draw_zone_interactive, draw_zones, load_zones, point_in_polygon, save_zones

ROOT = Path(__file__).resolve().parents[1]
ZONES_PATH = ROOT / "data" / "zones.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="chemin d'une vidéo (sinon webcam 0)")
    ap.add_argument("--draw-zone", action="store_true", help="dessiner la zone avant de commencer")
    ap.add_argument("--num-poses", type=int, default=2)
    ap.add_argument("--out", help="enregistrer la vidéo annotée (.mp4)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else 0)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {args.video or 'webcam'}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Aucune image lue.")

    zones = load_zones(ZONES_PATH)
    if args.draw_zone or not zones:
        z = draw_zone_interactive(frame)
        if z:
            zones = [z]
            save_zones(zones, ZONES_PATH)
            print(f"Zone sauvegardée dans {ZONES_PATH}")

    writer = None
    if args.out:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))

    detector = PoseDetector(num_poses=args.num_poses)
    t0, n_frames, ts = time.time(), 0, 0
    while ok:
        # Horodatage croissant obligatoire en mode VIDEO
        ts = int(cap.get(cv2.CAP_PROP_POS_MSEC)) if args.video else int((time.time() - t0) * 1000)
        ts = max(ts, n_frames)  # garantit la monotonie
        people = detector.detect(frame, ts)

        intrusion = False
        for i, pts in enumerate(people):
            cx, cy = hip_center(pts)
            inside = any(point_in_polygon(cx, cy, z["polygon"]) for z in zones)
            intrusion |= inside
            color = (0, 0, 255) if inside else (0, 255, 0)
            draw_skeleton(frame, pts, color)
            x1, y1, x2, y2 = bounding_box(pts)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"P{i} - {'INTERDIT' if inside else 'autorise'}"
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 6, (255, 0, 255), -1)

        draw_zones(frame, zones, alert=intrusion)
        n_frames += 1
        fps = n_frames / max(time.time() - t0, 1e-6)
        cv2.putText(frame, f"{fps:.1f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if intrusion:
            cv2.putText(frame, "ALERTE INTRUSION", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        if writer:
            writer.write(frame)
        cv2.imshow("Projet 2 - S1 (q: quitter, z: zone)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("z"):
            z = draw_zone_interactive(frame)
            if z:
                zones = [z]
                save_zones(zones, ZONES_PATH)
        ok, frame = cap.read()

    print(f"{n_frames} images traitées, {n_frames / max(time.time() - t0, 1e-6):.1f} fps en moyenne")
    detector.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
