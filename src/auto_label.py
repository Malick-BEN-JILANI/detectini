"""Pré-étiquetage automatique de NOS vidéos (marche / course / immobile / chute) — à vérifier par l'équipe.

    python -m src.auto_label                 # toutes les vidéos de data/raw/a_etiqueter/

Principe (indépendant du MLP, pour ne pas étiqueter les données avec le modèle qu'on veut évaluer) :
  * mesures cinématiques par image, en « troncs par seconde » (indépendant de la distance caméra) :
      - vitesse du centre des hanches          (déplacement dans l'image)
      - activité des jambes                    (chevilles relatives aux hanches : marche vers la caméra)
      - inclinaison du tronc par rapport à la verticale (chute)
  * seuils calibrés sur KTH / URFD (médianes : immobile 0,1 · marche 2,2 · course 5,5 troncs/s)
  * lissage (filtre médian 1 s), segments trop courts -> « incertain » (non utilisés)
  * la fin de chaque vidéo (20 % de la durée) est réservée au TEST (jamais vue à l'entraînement)

Sorties :
  data/labels/<video>.csv                     segments : debut_s, fin_s, classe, ensemble
  reports/etiquetage/<video>.png              planche de contrôle : courbes + images de chaque segment
Corriger le CSV à la main si besoin, puis : python -m src.cut_clips
"""
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import median_filter, uniform_filter1d  # noqa: E402

from src.extract import extract_video, fill_gaps  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "a_etiqueter"
CACHE = ROOT / "data" / "processed" / "landmarks" / "_a_etiqueter"
LABELS = ROOT / "data" / "labels"
FIGS = ROOT / "reports" / "etiquetage"
FPS = 25
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}

# Seuils (troncs / seconde, degrés) — calibrés sur les données publiques
IMMOBILE_HIP, IMMOBILE_LEGS = 0.6, 0.5
MARCHE_LEGS = 0.8
COURSE_HIP = 3.5
CHUTE_ANGLE, DEBOUT_ANGLE = 45, 20
MIN_SEG_S = 1.6          # > 30 images à 25 fps (une séquence)
VAL_RATIO, TEST_RATIO = 0.15, 0.15  # 70 % train · 15 % validation · 15 % test
COLORS = {"marche": "#2563eb", "course": "#ea580c", "immobile": "#16a34a", "chute": "#dc2626", "incertain": "#d1d5db"}


def features(lm: np.ndarray):
    xy = fill_gaps(lm)[..., :2]
    hip = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    k = int(FPS * 0.4)
    hip_v = np.full(len(xy), np.nan)
    hip_v[k:] = np.linalg.norm(hip[k:] - hip[:-k], axis=1) / torso / (k / FPS)
    rel = (xy[:, [27, 28]] - hip[:, None]) / torso
    k2 = int(FPS * 0.2)
    legs = np.full(len(xy), np.nan)
    legs[k2:] = np.linalg.norm(rel[k2:] - rel[:-k2], axis=2).mean(1) / (k2 / FPS)
    d = sh - hip
    angle = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))
    smooth = lambda a: uniform_filter1d(np.nan_to_num(a, nan=np.nanmedian(a)), FPS // 2)  # noqa: E731
    # Image inexploitable : personne non détectée, ou chevilles perdues (visibilité < 0,15).
    # Seuil bas volontaire : vue d'en haut, MediaPipe donne ~0,4 aux chevilles même bien visibles (KTH ~0,85).
    ankles_vis = np.nan_to_num(lm[:, [27, 28], 3], nan=0).min(1)
    bad = np.isnan(lm[:, 0, 0]) | (uniform_filter1d(ankles_vis, FPS // 2) < 0.15)
    hip_y = smooth(hip[:, 1] / torso)  # hauteur des hanches (y vers le bas), en troncs
    return smooth(hip_v), smooth(legs), smooth(angle), bad, hip_y


def label_frames(hip_v, legs, angle, missing, declared: str | None = None, hip_y=None):
    """declared = action jouée dans la vidéo (scénario filmé). Si elle est connue, les règles servent
    seulement à retirer les passages ambigus (demi-tours, arrêts) : les seuils de vitesse dépendent
    de l'angle de caméra et ne suffisent pas à distinguer marche et course d'une vue à l'autre."""
    n = len(hip_v)
    lab = np.array(["incertain"] * n, dtype=object)
    still = (hip_v < IMMOBILE_HIP) & (legs < IMMOBILE_LEGS)
    if declared is None:  # aucune information : règles seules (moins fiable)
        lab[(legs > MARCHE_LEGS) | ((hip_v > 0.8) & (hip_v < COURSE_HIP))] = "marche"
        lab[hip_v >= COURSE_HIP] = "course"
    elif declared == "marche":
        lab[(legs > MARCHE_LEGS) | (hip_v > 0.8)] = "marche"
    elif declared == "course":
        lab[(legs > 1.5) | (hip_v > 1.5)] = "course"  # en dessous : demi-tour / ralentissement
    lab[still] = "immobile"  # un vrai arrêt reste un arrêt, quelle que soit la vidéo
    lab[angle > 60] = "incertain"  # au sol / allongé : ni debout ni chute
    # lissage : étiquette majoritaire sur 1 s
    codes = {c: i for i, c in enumerate(COLORS)}
    inv = {i: c for c, i in codes.items()}
    lab = np.array([inv[c] for c in median_filter(np.array([codes[c] for c in lab]), size=FPS, mode="nearest")],
                   dtype=object)
    lab[missing] = "incertain"
    # chute : instant où le tronc passe de debout (< 20°) à incliné (> 45°) en moins de 1,5 s.
    # On garde UNIQUEMENT la descente (1,0 s avant -> 0,6 s après) : la position allongée et le relevé
    # ne sont pas des chutes et pollueraient la classe. Cherchée seulement dans les vidéos de chute.
    if declared in (None, "chute"):
        if declared == "chute":
            lab[:] = "incertain"  # dans une vidéo de chute, tout ce qui n'est pas la descente est jeté
        t = 0
        while t < n:
            a, b = max(0, t - int(1.0 * FPS)), min(n - 1, t + int(0.6 * FPS))
            # les hanches doivent descendre d'au moins 0,4 tronc (sinon : roulade / mouvement déjà au sol)
            drops = hip_y is None or hip_y[b] - hip_y[a] > 0.4
            if (angle[t] > CHUTE_ANGLE and angle[max(0, t - int(1.5 * FPS)):t].min(initial=90) < DEBOUT_ANGLE
                    and drops):
                lab[max(0, t - int(1.0 * FPS)):min(n, t + int(0.6 * FPS))] = "chute"
                t += int(1.5 * FPS)  # une seule détection par chute
            else:
                t += 1
    return lab


def segments(lab, duration, ensemble=None):
    segs, start = [], 0
    for t in range(1, len(lab) + 1):
        if t == len(lab) or lab[t] != lab[start]:
            segs.append([start / FPS, t / FPS, lab[start]])
            start = t
    df = pd.DataFrame(segs, columns=["debut_s", "fin_s", "classe"])
    short = (df["fin_s"] - df["debut_s"] < MIN_SEG_S) & (df["classe"] != "chute")
    df.loc[short, "classe"] = "incertain"
    # fusion des segments voisins de même classe
    df = df.groupby((df["classe"] != df["classe"].shift()).cumsum()).agg(
        debut_s=("debut_s", "first"), fin_s=("fin_s", "last"), classe=("classe", "first")).reset_index(drop=True)
    if ensemble:
        # Vidéo courte (une seule action) : elle part ENTIÈRE dans l'ensemble déclaré dans classes.csv,
        # sinon le découpage temporel enverrait toujours sa chute dans le train.
        df["ensemble"] = ensemble
        df[["debut_s", "fin_s"]] = df[["debut_s", "fin_s"]].round(2)
        return df
    # Découpage TEMPOREL de chaque vidéo : début -> train, puis val, fin -> test (jamais mélangés).
    # Un segment qui chevauche une frontière est coupé en deux (sinon un long segment part en entier
    # dans un seul ensemble et la validation peut rester vide).
    cuts = [duration * (1 - VAL_RATIO - TEST_RATIO), duration * (1 - TEST_RATIO)]
    rows = []
    for s in df.itertuples(index=False):
        bounds = [s.debut_s] + [c for c in cuts if s.debut_s < c < s.fin_s] + [s.fin_s]
        rows += [(a, b, s.classe) for a, b in zip(bounds[:-1], bounds[1:])]
    df = pd.DataFrame(rows, columns=["debut_s", "fin_s", "classe"])
    short = (df["fin_s"] - df["debut_s"] < MIN_SEG_S) & (df["classe"] != "chute")
    df.loc[short, "classe"] = "incertain"
    mid = (df["debut_s"] + df["fin_s"]) / 2
    df["ensemble"] = np.select([mid < cuts[0], mid < cuts[1]], ["train", "val"], "test")
    df[["debut_s", "fin_s"]] = df[["debut_s", "fin_s"]].round(2)
    return df


def contact_sheet(video: Path, df, hip_v, legs, angle, out: Path):
    keep = df[df["classe"] != "incertain"].reset_index(drop=True)
    n_img = min(len(keep), 24)
    cols = 6
    rows = int(np.ceil(n_img / cols)) if n_img else 0
    fig = plt.figure(figsize=(16, 4 + 2.4 * rows))
    gs = fig.add_gridspec(1 + rows, cols, height_ratios=[1.6] + [1] * rows)
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(len(hip_v)) / FPS
    ax.plot(t, hip_v, color="#111827", lw=1, label="vitesse hanches (troncs/s)")
    ax.plot(t, legs, color="#7c3aed", lw=1, label="activité jambes")
    ax.plot(t, angle / 20, color="#9ca3af", lw=1, label="inclinaison tronc / 20 (°)")
    for _, s in df.iterrows():
        ax.axvspan(s.debut_s, s.fin_s, color=COLORS[s.classe], alpha={"train": 0.2, "val": 0.4, "test": 0.6}[s.ensemble], lw=0)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 8)
    ax.set_xlabel("temps (s) — fond clair = train · moyen = validation · foncé = test")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.4) for c in COLORS.values()]
    ax.legend(ax.get_legend_handles_labels()[0] + handles, ax.get_legend_handles_labels()[1] + list(COLORS),
              ncol=8, fontsize=8, loc="upper right", frameon=False)
    ax.set_title(f"{video.name} — pré-étiquetage automatique", loc="left", fontweight="bold")
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    for i, s in keep.head(n_img).iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((s.debut_s + s.fin_s) / 2 * src_fps))
        ok, frame = cap.read()
        a = fig.add_subplot(gs[1 + i // cols, i % cols])
        if ok:
            a.imshow(cv2.cvtColor(cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2RGB))
        a.set_title(f"{s.debut_s:.0f}–{s.fin_s:.0f}s  {s.classe}" + (f"  [{s.ensemble}]" if s.ensemble != "train" else ""),
                    fontsize=8, color=COLORS[s.classe])
        a.axis("off")
    cap.release()
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    LABELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    videos = [v for v in sorted(SRC.glob("*")) if v.suffix.lower() in VIDEO_EXT]
    if not videos:
        raise SystemExit(f"Mettre les vidéos à étiqueter dans {SRC}")
    # Action jouée dans chaque vidéo, déclarée par l'équipe : data/raw/a_etiqueter/classes.csv
    # colonnes video, classe [, ensemble] — ensemble (train / val / test) seulement pour les vidéos courtes
    decl_csv = SRC / "classes.csv"
    decl_df = pd.read_csv(decl_csv) if decl_csv.exists() else pd.DataFrame(columns=["video", "classe"])
    declared = dict(zip(decl_df.video, decl_df.classe))
    forced = {} if "ensemble" not in decl_df else {
        v: e for v, e in zip(decl_df.video, decl_df.ensemble) if isinstance(e, str) and e}
    for v in videos:
        cache = CACHE / f"{v.stem}.npy"
        if cache.exists():
            lm = np.load(cache)
        else:
            print(f"Analyse MediaPipe : {v.name} ...", flush=True)
            lm, _ = extract_video(v, target_fps=FPS)
            np.save(cache, lm)
        hip_v, legs, angle, missing, hip_y = features(lm)
        decl = declared.get(v.name)
        if decl is None:
            print(f"  ! {v.name} absente de classes.csv : étiquetage par règles seules (moins fiable)")
        lab = label_frames(hip_v, legs, angle, missing, decl, hip_y)
        # Corrections manuelles après vérification visuelle (traçables) : data/labels/corrections.csv
        corr_csv = LABELS / "corrections.csv"
        if corr_csv.exists():
            for c in pd.read_csv(corr_csv).itertuples():
                if c.video == v.name:
                    lab[int(c.debut_s * FPS):int(c.fin_s * FPS)] = c.classe
                    print(f"  correction manuelle {c.debut_s}–{c.fin_s}s -> {c.classe} ({c.raison})")
        df = segments(lab, len(lm) / FPS, forced.get(v.name))
        df.insert(0, "video", v.name)
        df.to_csv(LABELS / f"{v.stem}.csv", index=False)
        contact_sheet(v, df, hip_v, legs, angle, FIGS / f"{v.stem}.png")
        tot = df.assign(duree=df.fin_s - df.debut_s).groupby(["classe", "ensemble"])["duree"].sum().round(1)
        print(f"\n{v.name} ({len(lm) / FPS:.0f} s) — durées par classe (s) :\n{tot.to_string()}")
    print(f"\nÉtiquettes : {LABELS}\nPlanches de contrôle : {FIGS}\nAprès vérification : python -m src.cut_clips")


if __name__ == "__main__":
    main()
