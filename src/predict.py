"""Tester le MLP entraîné sur une nouvelle vidéo.

    python -m src.predict data\\raw\\test\\ma_video.mp4
    python -m src.predict ma_video.mp4 --show                 # affiche la vidéo avec la prédiction
    python -m src.predict ma_video.mp4 --out reports\\pred.mp4 # enregistre la vidéo annotée
    python -m src.predict ma_video.mp4 --model reports\\experiments\\<run>\\model.pt

Le traitement est identique à l'entraînement : MediaPipe -> interpolation des trous ->
fenêtres de 30 images -> normalisation (hanches, tronc) -> standardisation (mu, sd du train) -> MLP.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from src.extract import SEQ_LEN, extract_video, fill_gaps, normalize
from src.pose import draw_skeleton
from src.train_mlp import MLP

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports" / "experiments"


def load_model(path: Path | None):
    if path is None:  # dernier run qui a un modèle sauvegardé
        path = max(EXP.glob("*/model.pt"), key=lambda p: p.parent.name)
    ckpt = torch.load(path, weights_only=False)
    cfg = ckpt["config"]
    model = MLP(SEQ_LEN * 33 * 2, cfg["hidden"], len(cfg["classes"]), cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["mu"], ckpt["sd"], cfg["classes"], path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--fps", type=float, default=25, help="cadence d'analyse (25 = comme KTH à l'entraînement)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    model, mu, sd, classes, mpath = load_model(args.model)
    print(f"Modèle : {mpath.parent.name}")

    lm, fps = extract_video(Path(args.video), target_fps=args.fps)
    print(f"Rééchantillonnage : {fps:.1f} images/s analysées")
    detected = int((~np.isnan(lm[:, 0, 0])).sum())
    print(f"Vidéo : {len(lm)} images ({len(lm) / fps:.1f} s), personne détectée sur {detected} ({detected / max(len(lm), 1):.0%})")
    lm_filled = fill_gaps(lm)

    # Prédiction sur chaque fenêtre de 30 images
    frame_label = [None] * len(lm)  # étiquette affichée pour chaque image
    preds, probs = [], []
    for start in range(0, len(lm) - SEQ_LEN + 1, args.stride):
        w = lm_filled[start:start + SEQ_LEN]
        if np.isnan(w).any():
            continue
        x = (normalize(w).reshape(1, -1) - mu) / sd
        with torch.no_grad():
            p = torch.softmax(model(torch.from_numpy(x.astype(np.float32))), 1)[0].numpy()
        k = int(p.argmax())
        preds.append(k)
        probs.append(p)
        for f in range(start + SEQ_LEN - args.stride, start + SEQ_LEN):
            frame_label[f] = (classes[k], float(p[k]))
        print(f"  {start / fps:6.1f}s – {(start + SEQ_LEN) / fps:5.1f}s : {classes[k]:9s} ({p[k]:.0%})")

    if not preds:
        raise SystemExit("Aucune fenêtre exploitable : la personne n'est pas assez détectée (corps entier visible ?).")
    counts = Counter(preds)
    print("\nRépartition des prédictions :")
    for k, n in counts.most_common():
        print(f"  {classes[k]:9s} {n:4d} fenêtres ({n / len(preds):.0%})")
    mean_p = np.mean(probs, 0)
    print(f"\n=> Classe majoritaire : {classes[counts.most_common(1)[0][0]].upper()}"
          f"  (probabilité moyenne : {', '.join(f'{c} {q:.0%}' for c, q in zip(classes, mean_p))})")

    if args.show or args.out:
        cap = cv2.VideoCapture(args.video)
        step = (cap.get(cv2.CAP_PROP_FPS) or fps) / fps  # mêmes images sautées qu'à l'analyse
        writer, src_i, next_keep = None, 0, 0.0
        for i in range(len(lm)):
            while True:
                ok, frame = cap.read()
                src_i += 1
                if not ok or src_i - 1 >= next_keep:
                    break
            if not ok:
                break
            next_keep += step
            # même redimensionnement qu'à l'extraction (coordonnées des points cohérentes)
            if frame.shape[1] < 480:
                frame = cv2.resize(frame, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            elif frame.shape[1] > 1280:
                frame = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
            if not np.isnan(lm[i, 0, 0]):
                draw_skeleton(frame, lm[i])
            if frame_label[i]:
                name, conf = frame_label[i]
                color = (0, 0, 255) if name == "chute" else (0, 200, 0)
                cv2.putText(frame, f"{name} {conf:.0%}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            if args.out:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if args.show:
                cv2.imshow("Prediction MLP (q: quitter)", frame)
                if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
                    break
        cap.release()
        if writer:
            writer.release()
            print(f"Vidéo annotée : {args.out}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
