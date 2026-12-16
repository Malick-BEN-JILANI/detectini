"""Analyse complète d'une vidéo de scénario : WP3 (cinématique) + WP4 (règles) + WP5 (MLP) + WP6 (bilan).

    python -m src.calibrate data\\raw\\scenarios\\scenario.mov          # une fois : zone, ligne, 3 m
    python -m src.analyze_scene data\\raw\\scenarios\\scenario.mov

Sorties dans reports/scenarios/<video>/ :
  journal_evenements.csv   horodatage, événement (intrusion, stationnement, course, chute, entrée, sortie)
  cinematique.csv          image par image : position, vitesse (m/s), accélération, direction, séjour en zone,
                           état par règles, prédiction du MLP
  video_annotee.mp4        boîte + label (identifiant, zone, mouvement, vitesse), zone, ligne, alertes
  carte_chaleur.png        positions occupées dans la scène
  cinematique.png          courbes vitesse / inclinaison / séjour avec les événements
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.events import detect, fusion  # noqa: E402
from src.extract import SEQ_LEN, extract_video, fill_gaps, normalize  # noqa: E402
from src.kinematics import compute, scene_to_px  # noqa: E402
from src.calibrate import scene_path  # noqa: E402
from src.pose import bounding_box, draw_skeleton  # noqa: E402
from src.predict import load_model  # noqa: E402
from src.stabilize import frames, homographies, warp_points  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FPS = 25
COL = {"immobile": (60, 170, 60), "marche": (230, 120, 40), "course": (30, 120, 240), "chute": (0, 0, 230)}


def mlp_per_frame(lm, model, mu, sd, classes):
    """Prédiction du MLP pour chaque image (fenêtre glissante de 30 images, pas de 5)."""
    lab = np.array([""] * len(lm), dtype=object)
    filled = fill_gaps(lm)
    for start in range(0, len(lm) - SEQ_LEN + 1, 5):
        w = filled[start:start + SEQ_LEN]
        if np.isnan(w).any():
            continue
        x = (normalize(w).reshape(1, -1) - mu) / sd
        with torch.no_grad():
            k = int(model(torch.from_numpy(x.astype(np.float32))).argmax())
        lab[start + SEQ_LEN - 5:start + SEQ_LEN] = classes[k]
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--no-video", action="store_true", help="ne pas écrire la vidéo annotée (plus rapide)")
    ap.add_argument("--no-stab", action="store_true", help="désactiver la compensation du mouvement de caméra")
    args = ap.parse_args()
    video = Path(args.video)
    out = ROOT / "reports" / "scenarios" / video.stem
    out.mkdir(parents=True, exist_ok=True)
    scene_file = scene_path(video)
    if not scene_file.exists():
        raise SystemExit(f"Calibrer d'abord la scène : python -m src.calibrate {args.video}")
    scene = json.loads(scene_file.read_text(encoding="utf-8-sig"))
    print(f"Calibration : {scene_file.name}")

    cache = out / "landmarks.npy"
    if cache.exists():
        lm = np.load(cache)
    else:
        print("Analyse MediaPipe ...", flush=True)
        lm, _ = extract_video(video, target_fps=FPS)
        np.save(cache, lm)
    w, h = next(frames(video, FPS)).shape[1::-1]
    spx = scene_to_px(scene, w, h)

    # --- compensation du mouvement de caméra : points ramenés dans l'image de référence
    ref_index = min(len(lm) - 1, int(scene.get("ref_t", len(lm) / 2 / FPS) * FPS))
    H = np.repeat(np.eye(3)[None], len(lm), axis=0)
    if not args.no_stab:
        hcache = out / "homographies.npy"
        if hcache.exists():
            H = np.load(hcache)
        else:
            print("Compensation du mouvement de caméra (homographies) ...", flush=True)
            H, rate = homographies(video, FPS, ref_index, lm)
            np.save(hcache, H)
            print(f"  {rate:.0%} des images recalées sur l'image de référence ({ref_index / FPS:.1f} s)")
    lm_st = lm.copy()
    for t in range(len(lm)):
        lm_st[t, :, :2] = warp_points(lm[t, :, :2], H[t])

    k = compute(lm_st, FPS, spx)                               # WP3
    journal, etat, comptage = detect(k, FPS, spx)              # WP4
    model, mu, sd, classes, _ = load_model(None)               # WP5
    k["etat_regles"] = etat
    # Le MLP reçoit la posture TELLE QUE FILMÉE : l'homographie recale le décor (plan) mais déformerait
    # le corps ; sur une fenêtre de 1,2 s le mouvement de caméra est négligeable.
    k["etat_mlp"] = mlp_per_frame(lm, model, mu, sd, classes)
    k["etat_fusion"] = fusion(k.etat_mlp, etat, k, FPS)       # MLP confirmé par l'angle du tronc
    k.round(4).to_csv(out / "cinematique.csv", index=False)
    journal.to_csv(out / "journal_evenements.csv", index=False)
    accord = (k.etat_mlp == k.etat_regles)[k.etat_mlp != ""].mean()
    print(journal.to_string(index=False))
    print(f"\nEntrées : {comptage['entrees']} · Sorties : {comptage['sorties']} · "
          f"accord MLP / règles : {accord:.0%} des images")

    # --- carte de chaleur (positions au sol)
    first = next(f for i, f in enumerate(frames(video, FPS)) if i == ref_index)  # image de référence
    fig, ax = plt.subplots(figsize=(8, 8 * h / w))
    ax.imshow(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), alpha=0.55)
    m = k.detecte & k.pied_x.notna()
    hb = ax.hexbin(k.pied_x[m], k.pied_y[m], gridsize=40, cmap="inferno", mincnt=1, alpha=0.75,
                   extent=(0, w, 0, h))
    poly = np.array(spx["zones"][0]["polygon"] + [spx["zones"][0]["polygon"][0]])
    ax.plot(poly[:, 0], poly[:, 1], color="red", lw=2, label="zone interdite")
    ax.plot(*np.array(spx["line"]).T, color="magenta", lw=2, label="ligne de passage")
    fig.colorbar(hb, ax=ax, fraction=0.03, label="images (1/25 s)")
    ax.set_axis_off()
    ax.legend(loc="lower right")
    ax.set_title("Carte de chaleur des positions", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "carte_chaleur.png", dpi=120)
    plt.close(fig)

    # --- courbes cinématiques + événements
    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axs[0].plot(k.t, k.vitesse_m_s, color="#111827", lw=1)
    axs[0].axhline(0.25, color="#16a34a", ls=":", lw=1)
    axs[0].axhline(2.2, color="#ea580c", ls=":", lw=1)
    axs[0].set_ylabel("vitesse (m/s)")
    axs[1].plot(k.t, k.angle_tronc, color="#7c3aed", lw=1)
    axs[1].set_ylabel("inclinaison tronc (°)")
    axs[2].fill_between(k.t, k.sejour_zone_s, color="#dc2626", alpha=0.4)
    axs[2].set_ylabel("séjour zone (s)")
    axs[2].set_xlabel("temps (s)")
    for _, e in journal.iterrows():
        for a in axs:
            a.axvline(e.t_s, color="#9ca3af", lw=0.6)
        axs[0].text(e.t_s, axs[0].get_ylim()[1] * 0.92, e.evenement, rotation=90, fontsize=7, va="top")
    axs[0].set_title("Cinématique et événements détectés (règles)", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "cinematique.png", dpi=120)
    plt.close(fig)

    if args.no_video:
        return
    # --- vidéo annotée
    print("Écriture de la vidéo annotée ...", flush=True)
    writer = cv2.VideoWriter(str(out / "video_annotee.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    ev_t = journal.t_s.to_numpy()
    n_in = n_out = 0
    trail = []
    for i, f in enumerate(frames(video, FPS)):
        if i >= len(k):
            break
        r = k.iloc[i]
        intr = bool(r.dans_zone)
        # zone, ligne et trajectoire sont définies dans l'image de référence : on les reprojette
        # dans l'image courante (inverse de l'homographie) pour qu'elles restent collées à la pièce
        Hinv = np.linalg.inv(H[i])
        to_frame = lambda pts: warp_points(np.float32(pts), Hinv)  # noqa: E731
        ov = f.copy()
        z = to_frame(spx["zones"][0]["polygon"]).astype(np.int32)
        cv2.fillPoly(ov, [z], (0, 0, 255) if intr else (0, 200, 255))
        cv2.addWeighted(ov, 0.18, f, 0.82, 0, f)
        cv2.polylines(f, [z], True, (0, 0, 255) if intr else (0, 200, 255), 2)
        cv2.line(f, *[tuple(map(int, p)) for p in to_frame(spx["line"])], (255, 0, 255), 2)
        if r.detecte and not np.isnan(lm[i, 0, 0]):
            draw_skeleton(f, lm[i], (0, 0, 255) if intr else (0, 255, 0))
            trail.append((r.hip_x, r.hip_y))
            trail = trail[-50:]
            x1, y1, x2, y2 = bounding_box(lm[i])
            mv = r.etat_fusion or r.etat_regles
            c = (0, 0, 255) if intr or mv == "chute" else COL.get(mv, (255, 255, 255))
            cv2.rectangle(f, (x1, y1), (x2, y2), c, 2)
            label = f"P1 | {'INTERDIT' if intr else 'autorise'} | {mv} | {r.vitesse_m_s:.1f} m/s"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 42, y1 - 6)
            cv2.rectangle(f, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), c, -1)
            cv2.putText(f, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if len(trail) > 1:
            tr = to_frame(trail).astype(int)
            cv2.polylines(f, [tr.reshape(-1, 1, 2)], False, (255, 255, 0), 2)
        recent = journal[(ev_t <= r.t) & (ev_t > r.t - 2.0)]  # alertes affichées 2 s
        n_in = int(((journal.evenement == "entree") & (ev_t <= r.t)).sum())
        n_out = int(((journal.evenement == "sortie") & (ev_t <= r.t)).sum())
        cv2.rectangle(f, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(f, f"{r.t:6.1f}s   entrees {n_in}  sorties {n_out}   sejour zone {r.sejour_zone_s:.1f}s",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for j, e in enumerate(recent.itertuples()):
            alert = e.evenement in ("intrusion_debut", "chute", "stationnement")
            cv2.putText(f, f"! {e.evenement.upper()} {e.detail}", (10, 62 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255) if alert else (255, 255, 255), 2)
        writer.write(f)
    writer.release()
    print(f"Résultats : {out}")


if __name__ == "__main__":
    main()
