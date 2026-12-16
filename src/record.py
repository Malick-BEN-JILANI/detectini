"""Enregistrement des vidéos d'entraînement, rangées par classe.

    python -m src.record

Touches :
    1 = marche   2 = course   3 = immobile   4 = chute
    ESPACE = démarrer / arrêter l'enregistrement de la classe choisie
    q = quitter

Chaque clip est sauvegardé dans data/raw/<classe>/<classe>_<date>.mp4.
Conseil : clips de 5 à 15 s, UNE seule action par clip, une seule personne dans le champ.
"""
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLASSES = {ord("1"): "marche", ord("2"): "course", ord("3"): "immobile", ord("4"): "chute"}


def main(camera: int = 0):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Webcam introuvable.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    label, writer, t_start = "marche", None, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer:
            writer.write(frame)

        view = frame.copy()
        state = f"REC {time.time() - t_start:4.1f}s" if writer else "pret"
        color = (0, 0, 255) if writer else (0, 255, 0)
        cv2.putText(view, f"classe: {label}  |  {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(view, "1 marche  2 course  3 immobile  4 chute  ESPACE rec  q quitter",
                    (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if writer:
            cv2.circle(view, (view.shape[1] - 25, 25), 10, (0, 0, 255), -1)
        cv2.imshow("Enregistrement", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in CLASSES and not writer:
            label = CLASSES[key]
        elif key == ord(" "):
            if writer:
                writer.release()
                writer = None
                print(f"  -> clip {label} sauvegardé ({time.time() - t_start:.1f} s)")
            else:
                out_dir = RAW / label
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{label}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                t_start = time.time()
                print(f"Enregistrement : {path.name}")

    if writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
