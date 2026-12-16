"""Interface web du projet : importer une vidéo, calibrer la scène à la souris, lancer l'analyse, voir les résultats.

    .venv\\Scripts\\streamlit run app.py

Elle ne refait aucun calcul elle-même : elle appelle les mêmes scripts que la ligne de commande
(src.analyze_scene, src.evaluate_scene) et affiche les fichiers qu'ils produisent dans reports/scenarios/<video>/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from src.calibrate import prepare, scene_path
from src.kinematics import FOCALE_MM

ROOT = Path(__file__).resolve().parent
SCEN = ROOT / "data" / "raw" / "scenarios"
VIDEO_EXT = (".mov", ".mp4", ".avi", ".mkv")
# couleurs (BGR) et nombre de points de chaque élément de la calibration
ELEMENTS = {"zone": ("Zone interdite (polygone, 3 points ou plus)", (0, 0, 255), None),
            "line": ("Ligne de la porte (2 points)", (255, 0, 255), 2),
            "ref": ("Distance de référence au sol (2 points)", (0, 200, 0), 2)}

st.set_page_config(page_title="Analyse cinématique des flux humains", layout="wide")
st.title("Analyse cinématique des flux humains")
st.caption("MediaPipe Pose · zones interdites · cinématique · règles et MLP")


# ------------------------------------------------------------------ outils
def out_dir(video: Path) -> Path:
    return ROOT / "reports" / "scenarios" / video.stem


def video_info(video: Path):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n / fps


@st.cache_data(show_spinner=False)
def read_frame(video: str, t: float):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return prepare(frame) if ok else None


def draw(frame, pts):
    view = frame.copy()
    for key, (_, color, _) in ELEMENTS.items():
        p = pts[key]
        if len(p) >= 2:
            cv2.polylines(view, [np.array(p, np.int32)], key == "zone" and len(p) >= 3, color, 2)
        for q in p:
            cv2.circle(view, tuple(map(int, q)), 5, color, -1)
    return Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))


def load_points(video: Path, w, h):
    """Points d'une calibration existante (coordonnées normalisées -> pixels)."""
    pts = {"zone": [], "line": [], "ref": []}
    metres, ref_t, focale = 3.0, None, FOCALE_MM
    if scene_path(video).exists():
        s = json.loads(scene_path(video).read_text(encoding="utf-8-sig"))
        px = lambda ps: [[x * w, y * h] for x, y in ps]  # noqa: E731
        pts = {"zone": px(s["zones"][0]["polygon"]) if s["zones"] else [], "line": px(s["line"]),
               "ref": px(s["ref"]["points"])}
        metres, ref_t, focale = s["ref"]["metres"], s.get("ref_t"), s.get("focale_mm", FOCALE_MM)
    return pts, metres, ref_t, focale


def run(cmd, log):
    """Lance un script du projet et affiche sa sortie au fur et à mesure."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "GLOG_minloglevel": "2", "TF_CPP_MIN_LOG_LEVEL": "3"}
    p = subprocess.Popen([sys.executable, "-m", *cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    lines = []
    for line in p.stdout:
        if line.strip() and not line.startswith(("W0000", "I0000", "INFO", "WARNING")):
            lines.append(line.rstrip())
            log.code("\n".join(lines[-25:]))
    return p.wait() == 0


def web_video(src: Path) -> Path | None:
    """OpenCV écrit en mp4v, que les navigateurs ne lisent pas : conversion en H.264 avec ffmpeg."""
    dst = src.with_name(src.stem + "_web.mp4")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    return dst if r.returncode == 0 else None


# ------------------------------------------------------------------ 1. choix de la vidéo
with st.sidebar:
    st.header("1. Vidéo")
    up = st.file_uploader("Importer une vidéo", type=[e[1:] for e in VIDEO_EXT])
    if up is not None and st.session_state.get("dernier_import") != (up.name, up.size):
        SCEN.mkdir(parents=True, exist_ok=True)
        dest = SCEN / up.name
        if not dest.exists() or dest.stat().st_size != up.size:
            dest.write_bytes(up.getbuffer())
        st.session_state.dernier_import = (up.name, up.size)
        st.session_state.choix = up.name  # sélectionner la vidéo importée (une seule fois)
    videos = sorted(p.name for p in SCEN.glob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        st.info("Importez une vidéo pour commencer.")
        st.stop()
    nom = st.selectbox("Vidéo à analyser", videos, key="choix")
    video = SCEN / nom
    fps_src, duree = video_info(video)
    st.write(f"Durée : {duree:.0f} s · {fps_src:.0f} images/s")
    st.write("Calibration : " + ("✅ faite" if scene_path(video).exists() else "❌ à faire"))
    st.write("Analyse : " + ("✅ faite" if (out_dir(video) / "journal_evenements.csv").exists() else "❌ à faire"))

tab_cal, tab_ana, tab_res, tab_eval = st.tabs(["2. Calibration", "3. Analyse", "4. Résultats", "5. Évaluation"])

# ------------------------------------------------------------------ 2. calibration
with tab_cal:
    first = read_frame(str(video), 0.0)
    h, w = first.shape[:2]
    if st.session_state.get("cal_video") != nom:  # nouvelle vidéo : on recharge sa calibration
        pts, metres, ref_t, focale = load_points(video, w, h)
        st.session_state.update(cal_video=nom, pts=pts, metres=metres, last_click=None, focale=focale,
                                ref_t=ref_t if ref_t is not None else round(duree / 2, 1))
    pts = st.session_state.pts

    c1, c2 = st.columns([1, 3])
    with c1:
        st.markdown("**Image de référence**")
        ref_t = st.slider("Instant (s)", 0.0, float(max(duree - 0.1, 0.1)), float(st.session_state.ref_t), 0.1,
                          help="Choisir une image où le sol, la zone et la porte sont bien visibles.")
        st.session_state.ref_t = ref_t
        mode = st.radio("Élément à placer", list(ELEMENTS), format_func=lambda k: ELEMENTS[k][0])
        st.session_state.metres = st.number_input("Longueur réelle de la référence (m)", 0.1, 50.0,
                                                  float(st.session_state.metres), 0.1)
        objectifs = {"1x (26 mm, objectif principal)": 26, "0.5x (13 mm, grand-angle)": 13, "Téléobjectif (77 mm)": 77}
        foc = st.session_state.get("focale", FOCALE_MM)
        choix = st.selectbox("Objectif du téléphone", list(objectifs),
                             index=list(objectifs.values()).index(foc) if foc in objectifs.values() else 0,
                             help="Sert à mesurer la vitesse vers / loin de la caméra (taille apparente du corps).")
        st.session_state.focale = objectifs[choix]
        b1, b2 = st.columns(2)
        if b1.button("↩ Dernier point", width="stretch") and pts[mode]:
            pts[mode].pop()
            st.rerun()
        if b2.button("🗑 Effacer", width="stretch"):
            pts[mode] = []
            st.rerun()
        for k, (label, _, n) in ELEMENTS.items():
            need = 3 if n is None else n
            st.write(("✅ " if len(pts[k]) >= need else "⬜ ") + f"{label.split(' (')[0]} : {len(pts[k])} point(s)")
        pret = len(pts["zone"]) >= 3 and len(pts["line"]) == 2 and len(pts["ref"]) == 2
        if st.button("💾 Enregistrer la calibration", type="primary", disabled=not pret, width="stretch"):
            norm = lambda ps: [[round(x / w, 5), round(y / h, 5)] for x, y in ps]  # noqa: E731
            scene = {"video": nom, "frame_size": [w, h], "ref_t": round(ref_t, 2),
                     "zones": [{"name": "zone_interdite", "polygon": norm(pts["zone"])}],
                     "line": norm(pts["line"]), "ref": {"points": norm(pts["ref"]), "metres": st.session_state.metres},
                     "focale_mm": st.session_state.focale}
            scene_path(video).write_text(json.dumps(scene, indent=2), encoding="utf-8")
            # l'image de référence a pu changer : les homographies en cache ne sont plus valables
            (out_dir(video) / "homographies.npy").unlink(missing_ok=True)
            px_m = np.linalg.norm(np.subtract(*pts["ref"])) / st.session_state.metres
            st.success(f"Calibration enregistrée ({px_m:.0f} px par mètre).")
    with c2:
        st.markdown(f"**Cliquez sur l'image pour placer : {ELEMENTS[mode][0].lower()}**")
        frame = read_frame(str(video), ref_t)
        click = streamlit_image_coordinates(draw(frame, pts), width=w, key="cal_img")
        if click and (click["x"], click["y"], click.get("unix_time")) != st.session_state.last_click:
            st.session_state.last_click = (click["x"], click["y"], click.get("unix_time"))
            n = ELEMENTS[mode][2]
            if n is not None and len(pts[mode]) >= n:
                pts[mode] = []  # segment déjà complet : on recommence
            pts[mode].append([click["x"], click["y"]])
            st.rerun()
        st.caption("Rouge = zone interdite · violet = porte · vert = distance de référence")

# ------------------------------------------------------------------ 3. analyse
with tab_ana:
    if not scene_path(video).exists():
        st.warning("Faites d'abord la calibration (onglet 2).")
    else:
        stab = st.checkbox("La caméra bouge (compenser le mouvement)", value=True,
                           help="Décocher si la caméra est sur un trépied : l'analyse est plus rapide.")
        st.caption("Durée indicative : environ 1 minute de calcul par minute de vidéo, plus l'écriture de la vidéo.")
        if st.button("▶ Lancer l'analyse", type="primary"):
            log = st.empty()
            with st.spinner("Analyse en cours ..."):
                ok = run(["src.analyze_scene", str(video)] + ([] if stab else ["--no-stab"]), log)
            if ok:
                with st.spinner("Préparation de la vidéo pour le navigateur ..."):
                    web_video(out_dir(video) / "video_annotee.mp4")
                st.success("Analyse terminée : voir l'onglet 4. Résultats.")
            else:
                st.error("L'analyse a échoué : voir le message ci-dessus.")

# ------------------------------------------------------------------ 4. résultats
with tab_res:
    out = out_dir(video)
    if not (out / "journal_evenements.csv").exists():
        st.info("Pas encore de résultats : lancez l'analyse (onglet 3).")
    else:
        j = pd.read_csv(out / "journal_evenements.csv")
        k = pd.read_csv(out / "cinematique.csv", usecols=["t", "vitesse_m_s", "dans_zone"])
        n = lambda e: int((j.evenement == e).sum())  # noqa: E731
        m = st.columns(6)
        m[0].metric("Intrusions", n("intrusion_debut"))
        m[1].metric("Temps en zone", f"{k.dans_zone.sum() / 25:.0f} s")
        m[2].metric("Stationnements", n("stationnement"))
        m[3].metric("Chutes (règles)", n("chute"))
        m[4].metric("Entrées / sorties", f"{n('entree')} / {n('sortie')}")
        m[5].metric("Vitesse max", f"{k.vitesse_m_s.max():.1f} m/s")

        v = web_video(out / "video_annotee.mp4") if (out / "video_annotee.mp4").exists() else None
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Vidéo annotée")
            if v:
                st.video(str(v))
            else:
                st.info("Vidéo annotée non disponible.")
        with c2:
            st.subheader("Journal des événements")
            st.dataframe(j[["horodatage", "evenement", "detail"]], hide_index=True, width="stretch",
                         height=420)
            st.download_button("Télécharger le journal (CSV)", (out / "journal_evenements.csv").read_bytes(),
                               f"{video.stem}_journal.csv", "text/csv")
            st.download_button("Télécharger la cinématique (CSV)", (out / "cinematique.csv").read_bytes(),
                               f"{video.stem}_cinematique.csv", "text/csv")
        c1, c2 = st.columns(2)
        if (out / "carte_chaleur.png").exists():
            c1.subheader("Carte de chaleur")
            c1.image(str(out / "carte_chaleur.png"))
        if (out / "cinematique.png").exists():
            c2.subheader("Vitesse, inclinaison, séjour en zone")
            c2.image(str(out / "cinematique.png"))

# ------------------------------------------------------------------ 5. évaluation (vérité terrain)
with tab_eval:
    st.markdown("Notez les **vrais** horaires des événements (en secondes) pour mesurer la qualité du système.")
    vfile = video.with_name(f"{video.stem}_verite.csv")
    gt = pd.read_csv(vfile) if vfile.exists() else pd.DataFrame(
        {"type": ["intrusion", "stationnement", "course", "chute", "entree", "sortie"],
         "debut_s": [np.nan] * 6, "fin_s": [np.nan] * 6, "valeur": [np.nan] * 6})
    types = ["intrusion", "stationnement", "course", "chute", "entree", "sortie", "vitesse_marche", "vitesse_course"]
    gt = st.data_editor(gt, num_rows="dynamic", width="stretch", column_config={
        "type": st.column_config.SelectboxColumn("type", options=types, required=True),
        "debut_s": st.column_config.NumberColumn("début (s)", min_value=0.0, format="%.2f"),
        "fin_s": st.column_config.NumberColumn("fin (s)", min_value=0.0, format="%.2f"),
        "valeur": st.column_config.NumberColumn("distance (m), pour les vitesses", min_value=0.0)})
    st.caption("Entrée / sortie : même valeur en début et fin. Vitesse : intervalle chronométré + distance parcourue.")
    if st.button("✅ Enregistrer et évaluer", type="primary"):
        gt = gt.dropna(subset=["type", "debut_s"])
        gt["fin_s"] = gt.fin_s.fillna(gt.debut_s)
        gt.to_csv(vfile, index=False)
        if not (out_dir(video) / "journal_evenements.csv").exists():
            st.warning("Vérité terrain enregistrée. Lancez l'analyse pour pouvoir évaluer.")
        else:
            run(["src.evaluate_scene", str(video)], st.empty())
    ev = out_dir(video) / "evaluation.csv"
    if ev.exists():
        st.subheader("Résultat de l'évaluation")
        st.dataframe(pd.read_csv(ev), hide_index=True, width="stretch")
