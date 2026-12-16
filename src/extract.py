"""Vidéos -> séquences de points articulaires prêtes pour l'apprentissage (étapes 2 et 4).

    python -m src.extract                # traite data/raw/<classe>/*.mp4|avi
    python -m src.extract --stride 10    # pas entre deux fenêtres (défaut 5)

Sorties :
    data/processed/landmarks/<classe>/<video>.npy   points bruts (T, 33, 4) : x, y (px), z, visibilité
    data/processed/sequences.npz                    X (N, 30, 33, 2), y (N,), video (N,), classes
    data/processed/resume.csv                       nombre d'images / séquences par vidéo

Normalisation (cahier des charges) : points centrés sur le centre des hanches,
mis à l'échelle par la taille du tronc (épaules -> hanches). Le modèle devient ainsi
indépendant de la position dans l'image et de la distance à la caméra.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.pose import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER, PoseDetector

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CLASSES = ["marche", "course", "immobile", "chute"]
SEQ_LEN = 30
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def extract_video(path: Path, target_fps: float | None = None) -> tuple[np.ndarray, float]:
    """Retourne ((T, 33, 4), fps effectif) ; NaN quand aucune personne n'est détectée sur l'image.

    target_fps : rééchantillonne la vidéo (ex. 25) pour qu'une fenêtre de 30 images couvre la même
    durée qu'à l'entraînement (KTH = 25 fps). Indispensable pour une vidéo de téléphone à 60 fps.
    """
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1.0, fps / target_fps) if target_fps else 1.0
    detector = PoseDetector(num_poses=1)
    frames, i, next_keep = [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i < next_keep:  # image sautée (rééchantillonnage)
            i += 1
            continue
        next_keep += step
        if frame.shape[1] < 480:  # petites vidéos (KTH 160×120) : agrandir aide MediaPipe
            frame = cv2.resize(frame, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        elif frame.shape[1] > 1280:  # vidéos HD de téléphone : réduire accélère sans perte utile
            frame = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
        people = detector.detect(frame, int(i * 1000 / fps))
        frames.append(people[0] if people else np.full((33, 4), np.nan, np.float32))
        i += 1
    detector.close()
    cap.release()
    out_fps = fps / step
    return (np.stack(frames) if frames else np.empty((0, 33, 4), np.float32)), out_fps


def normalize(seq: np.ndarray) -> np.ndarray:
    """(T, 33, 4) -> (T, 33, 2) centré sur les hanches et divisé par la taille du tronc."""
    xy = seq[..., :2]
    hips = (xy[:, LEFT_HIP] + xy[:, RIGHT_HIP]) / 2
    shoulders = (xy[:, LEFT_SHOULDER] + xy[:, RIGHT_SHOULDER]) / 2
    torso = np.linalg.norm(shoulders - hips, axis=1).mean()
    # Centrage sur la hanche de la 1re image : on garde le déplacement dans la fenêtre
    # (indispensable pour distinguer marche / course / immobile).
    return ((xy - hips[0]) / max(torso, 1e-6)).astype(np.float32)


MAX_GAP = 5  # nombre max d'images manquantes consécutives comblées par interpolation
# Pas entre deux fenêtres, par classe : petit pour les classes rares, grand pour "immobile"
# (rééquilibre le nombre de séquences sans dupliquer de données).
STRIDES = {"marche": 5, "course": 1, "immobile": 15, "chute": 1}


def fill_gaps(lm: np.ndarray, max_gap: int = MAX_GAP) -> np.ndarray:
    """Interpolation linéaire des trous courts (personne perdue 1 à max_gap images)."""
    lm = lm.copy()
    missing = np.isnan(lm[:, 0, 0])
    t = np.arange(len(lm))
    i = 0
    while i < len(lm):
        if missing[i]:
            j = i
            while j < len(lm) and missing[j]:
                j += 1
            if i > 0 and j < len(lm) and j - i <= max_gap:  # trou encadré par deux détections
                a, b = lm[i - 1], lm[j]
                for k in range(i, j):
                    alpha = (t[k] - (i - 1)) / (j - (i - 1))
                    lm[k] = (1 - alpha) * a + alpha * b
            i = j
        else:
            i += 1
    return lm


def windows(landmarks: np.ndarray, stride: int):
    landmarks = fill_gaps(landmarks)
    for start in range(0, len(landmarks) - SEQ_LEN + 1, stride):
        w = landmarks[start:start + SEQ_LEN]
        if not np.isnan(w).any():  # on ignore les fenêtres où la personne est perdue
            yield normalize(w)


def cache_path(video: Path) -> Path:
    return OUT / "landmarks" / video.parent.name / f"{video.stem}.npy"


TARGET_FPS = 25  # cadence commune (KTH = 25 fps) : une fenêtre de 30 images ≈ 1,2 s pour toutes les sources


def extract_to_cache(video: Path) -> str:
    lm, _ = extract_video(video, target_fps=TARGET_FPS)
    cache = cache_path(video)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, lm)
    return f"{video.parent.name}/{video.name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=0, help="pas commun (0 = pas par classe, voir STRIDES)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    # 1) Extraction MediaPipe en parallèle (seulement les vidéos pas encore en cache)
    all_videos = [v for label in CLASSES for v in sorted((RAW / label).glob("*")) if v.suffix.lower() in VIDEO_EXT]
    todo = [v for v in all_videos if not cache_path(v).exists()]
    if todo:
        print(f"Extraction de {len(todo)} vidéos sur {args.workers} processus...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(extract_to_cache, v) for v in todo]
            for k, f in enumerate(as_completed(futures), 1):
                print(f"  [{k}/{len(todo)}] {f.result()}", flush=True)

    # 2) Construction des séquences
    X, y, vids, rows = [], [], [], []
    for label_id, label in enumerate(CLASSES):
        for video in [v for v in all_videos if v.parent.name == label]:
            lm = np.load(cache_path(video))
            detected = int((~np.isnan(lm[:, 0, 0])).sum())
            seqs = list(windows(lm, args.stride or STRIDES[label]))
            X += seqs
            y += [label_id] * len(seqs)
            vids += [f"{label}/{video.name}"] * len(seqs)
            rows.append({"classe": label, "video": video.name, "images": len(lm),
                         "images_detectees": detected, "sequences": len(seqs)})
            print(f"{label:9s} {video.name:40s} {len(lm):5d} images  {detected:5d} détectées  {len(seqs):4d} séquences")

    if not X:
        raise SystemExit(f"Aucune vidéo trouvée dans {RAW}/<classe>/ (classes : {', '.join(CLASSES)}).")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sequences.npz", X=np.stack(X), y=np.array(y), video=np.array(vids),
                        classes=np.array(CLASSES))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "resume.csv", index=False)
    print("\nSéquences par classe :")
    print(df.groupby("classe")[["video", "sequences"]].agg({"video": "count", "sequences": "sum"}))
    print(f"\nTotal : {len(X)} séquences -> {OUT / 'sequences.npz'}")


if __name__ == "__main__":
    main()
