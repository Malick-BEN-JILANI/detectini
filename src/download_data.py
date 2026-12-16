"""Téléchargement des jeux de données publics et rangement par classe dans data/raw/<classe>/.

    python -m src.download_data

Sources (usage académique / recherche — à citer dans le rapport) :
  * KTH Human Actions (Schüldt, Laptev, Caputo, ICPR 2004) — 25 personnes × 4 scénarios, 160×120, 25 fps
        walking    -> marche
        running    -> course
        handwaving -> immobile  (personne debout sur place, seuls les bras bougent)
  * UR Fall Detection (Kwolek, Kepski, 2014) — 30 chutes, caméra frontale (cam0)
        fall-XX    -> chute, découpée grâce aux étiquettes image par image (0 = en train de tomber)
"""
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DL = RAW / "_downloads"

KTH = {"walking": "marche", "running": "course", "handwaving": "immobile"}
KTH_URL = "https://www.csc.kth.se/cvap/actions/{}.zip"
URFD_URL = "http://fenix.ur.edu.pl/~mkepski/ds/data/{}"
FALL_MARGIN = 15  # images gardées avant et après la phase de chute


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  téléchargement {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # curl (inclus dans Windows 10+) : le serveur KTH bloque le client urllib de Python.
    # -C - reprend un téléchargement interrompu.
    subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "--retry", "3", "-o", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


def download_kth():
    for action, label in KTH.items():
        out = RAW / label
        out.mkdir(parents=True, exist_ok=True)
        if any(out.glob("kth_*.avi")):
            print(f"KTH {action}: déjà présent")
            continue
        zpath = fetch(KTH_URL.format(action), DL / f"{action}.zip")
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if n.endswith(".avi")]
            for n in names:
                (out / f"kth_{Path(n).name}").write_bytes(z.read(n))
        zpath.unlink()  # on ne garde que les vidéos
        print(f"KTH {action}: {len(names)} vidéos -> {out}")


def download_urfd_falls():
    out = RAW / "chute"
    out.mkdir(parents=True, exist_ok=True)
    csv = fetch(URFD_URL.format("urfall-cam0-falls.csv"), DL / "urfall-cam0-falls.csv")
    labels = pd.read_csv(csv, header=None, usecols=[0, 1, 2], names=["seq", "frame", "label"])
    n = 0
    for seq, g in labels.groupby("seq"):
        dest = out / f"urfd_{seq}.mp4"
        if dest.exists():
            n += 1
            continue
        falling = g.loc[g["label"] == 0, "frame"]
        if falling.empty:
            continue
        video = fetch(URFD_URL.format(f"{seq}-cam0.mp4"), DL / f"{seq}-cam0.mp4")
        first, last = falling.min() - FALL_MARGIN, falling.max() + FALL_MARGIN  # numéros d'image (1 = première)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer, i = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if first <= i <= last:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
        cap.release()
        if writer:
            writer.release()
            n += 1
        video.unlink()
    print(f"URFD : {n} clips de chute -> {out}")


if __name__ == "__main__":
    download_kth()
    download_urfd_falls()
    shutil.rmtree(DL, ignore_errors=True)
    print("Terminé. Lancer ensuite : python -m src.extract")
