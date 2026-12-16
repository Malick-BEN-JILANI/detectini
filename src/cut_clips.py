"""Découpe nos vidéos selon les étiquettes vérifiées (data/labels/*.csv) et range les clips par classe.

    python -m src.cut_clips

  -> data/raw/<classe>/moi_<video>_<ensemble>_<n>.mp4   avec ensemble = train / val / test
     (train_mlp.py lit l'ensemble dans le nom : le test reste la fin de chaque vidéo, jamais vue)
Les segments « incertain » sont ignorés. Les clips sont réduits à 960 px de large.
"""
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "a_etiqueter"
LABELS = ROOT / "data" / "labels"
RAW = ROOT / "data" / "raw"


def cut(video: Path, df: pd.DataFrame):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows = df[df["classe"] != "incertain"].reset_index(drop=True)
    for i, s in rows.iterrows():
        # L'ensemble est écrit dans le nom : train_mlp.py le respecte (pas de re-tirage au hasard)
        out_dir = RAW / s.classe
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"moi_{video.stem}_{s.ensemble}_{i:02d}.mp4"
        if out.exists():
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s.debut_s * fps))
        writer = None
        for _ in range(int((s.fin_s - s.debut_s) * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > 1280:
                frame = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if writer:
            writer.release()
        print(f"  {s.classe:9s} {s.ensemble:5s} {s.debut_s:7.1f}–{s.fin_s:7.1f}s -> {out.relative_to(ROOT)}")
    cap.release()


def main():
    for csv in sorted(LABELS.glob("*.csv")):
        if csv.name == "corrections.csv":  # corrections manuelles, déjà appliquées par auto_label
            continue
        df = pd.read_csv(csv)
        video = SRC / df["video"].iloc[0]
        print(f"{video.name} :")
        cut(video, df)
    print("Terminé. Ensuite : python -m src.extract puis python -m src.train_mlp --name mlp_avec_mes_videos")


if __name__ == "__main__":
    main()
