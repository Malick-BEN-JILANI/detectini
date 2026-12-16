"""Mesure de la vitesse du pipeline (exigence du cahier des charges : ≥ 15 images / s).

    python -m src.benchmark_fps data\\raw\\scenarios\\IMG_9801.mov            # 500 images
    python -m src.benchmark_fps data\\raw\\scenarios\\IMG_9801.mov --n 1000

Chaque étape est chronométrée séparément, image par image, sur le CPU :
  lecture        décodage de la vidéo + redimensionnement (960 px)
  mediapipe      détection des 33 points (WP1)
  stabilisation  points ORB + homographie (compensation de la caméra qui bouge)
  zone           test point dans polygone (WP2)
  mlp            normalisation des 30 dernières images + prédiction (WP5), à CHAQUE image (cas le plus lourd)
  cinematique    vitesse, accélération, règles d'événements (WP3 + WP4), coût ramené à une image
  affichage      squelette + boîte + texte dessinés sur l'image (WP6)
Résultat : reports/fps.csv
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.calibrate import scene_path
from src.events import detect
from src.extract import SEQ_LEN, normalize
from src.kinematics import compute, scene_to_px
from src.pose import PoseDetector, bounding_box, draw_skeleton
from src.predict import load_model
from src.stabilize import Recaleur, frames
from src.zones import point_in_polygon

ROOT = Path(__file__).resolve().parents[1]
FPS = 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--n", type=int, default=500, help="nombre d'images mesurées")
    args = ap.parse_args()
    video = Path(args.video)
    scene = json.loads(scene_path(video).read_text(encoding="utf-8-sig"))

    torch.set_num_threads(1)  # MLP sur 1 cœur : mesure prudente
    model, mu, sd, classes, _ = load_model(None)
    model.eval()
    det = PoseDetector(num_poses=1)

    it = frames(video, FPS)
    first = next(it)
    h, w = first.shape[:2]
    spx = scene_to_px(scene, w, h)
    poly = spx["zones"][0]["polygon"]
    recale = Recaleur(first, None)

    T = {k: [] for k in ("lecture", "mediapipe", "stabilisation", "zone", "mlp", "affichage")}
    lm_all, i = [], 0
    while i < args.n:
        t0 = time.perf_counter()
        f = next(it, None)
        if f is None:
            break
        t1 = time.perf_counter()
        people = det.detect(f, int((i + 1) * 1000 / FPS))
        lm = people[0] if people else np.full((33, 4), np.nan, np.float32)
        lm_all.append(lm)
        t2 = time.perf_counter()

        recale(f, lm)
        t3 = time.perf_counter()

        if not np.isnan(lm[0, 0]):
            feet = (lm[27, :2] + lm[28, :2]) / 2
            point_in_polygon(feet[0], feet[1], poly)
        t4 = time.perf_counter()

        if len(lm_all) >= SEQ_LEN:
            win = np.stack(lm_all[-SEQ_LEN:])
            if not np.isnan(win).any():
                x = (normalize(win).reshape(1, -1) - mu) / sd
                with torch.no_grad():
                    model(torch.from_numpy(x.astype(np.float32))).argmax()
        t5 = time.perf_counter()

        if not np.isnan(lm[0, 0]):
            draw_skeleton(f, lm, (0, 255, 0))
            x1, y1, x2, y2 = bounding_box(lm)
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(f, "P1 | autorise | marche | 1.0 m/s", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        t6 = time.perf_counter()

        for key, a, b in (("lecture", t0, t1), ("mediapipe", t1, t2), ("stabilisation", t2, t3),
                          ("zone", t3, t4), ("mlp", t4, t5), ("affichage", t5, t6)):
            T[key].append(b - a)
        i += 1
    det.close()

    lm_all = np.stack(lm_all)
    t0 = time.perf_counter()
    kin = compute(lm_all, FPS, spx)
    detect(kin, FPS, spx)
    T["cinematique"] = [(time.perf_counter() - t0) / len(lm_all)] * len(lm_all)

    ms = {k: 1000 * np.mean(v) for k, v in T.items()}
    total = sum(ms.values())
    sans_stab = total - ms["stabilisation"]
    rows = [{"etape": k, "ms_par_image": round(v, 2), "part": f"{v / total:.0%}"} for k, v in ms.items()]
    rows += [{"etape": "TOTAL (avec stabilisation)", "ms_par_image": round(total, 2), "part": f"{1000 / total:.1f} fps"},
             {"etape": "TOTAL (caméra fixe, sans stabilisation)", "ms_par_image": round(sans_stab, 2),
              "part": f"{1000 / sans_stab:.1f} fps"}]
    res = pd.DataFrame(rows)
    out = ROOT / "reports" / "fps.csv"
    res.to_csv(out, index=False)
    print(f"Vidéo {video.name} · {len(lm_all)} images {w}×{h} · CPU : {platform.processor() or platform.machine()}")
    print(res.to_string(index=False))
    print(f"\nObjectif ≥ 15 fps : {'ATTEINT' if 1000 / total >= 15 else 'NON atteint'} "
          f"({1000 / total:.1f} fps avec stabilisation, {1000 / sans_stab:.1f} fps sans)\nRésultat : {out}")


if __name__ == "__main__":
    main()
