"""WP3 — Grandeurs cinématiques à partir des points articulaires (une personne).

Pour chaque image : position du centre des hanches (px et m), vitesse (px/s, m/s), accélération (m/s²),
direction du déplacement (degrés), inclinaison du tronc, hauteur des hanches, présence dans la zone
et temps de séjour cumulé dans la zone. Lissage par moyenne mobile (bruit de MediaPipe).
"""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter, uniform_filter1d

from src.extract import fill_gaps
from src.zones import point_in_polygon

SMOOTH_S = 0.4  # fenêtre de la moyenne mobile (s)
# Vitesse en PROFONDEUR (vers / loin de la caméra) à partir de la taille apparente du tronc :
# distance = focale × taille réelle / taille en pixels (modèle sténopé). Sans elle, une course face à la
# caméra bouge peu à l'écran et ressemble à une marche.
TORSO_M = 0.50         # longueur réelle épaules -> hanches d'un adulte (m)
FOCALE_MM = 26         # focale équivalente 24×36 de l'objectif (iPhone 1x = 26 mm, 0.5x = 13 mm)
DEBOUT_MAX_DEG = 30    # la taille du tronc n'est fiable que debout (penché ou couché, il paraît plus court)
V_PROF_MAX = 5.0       # plafond physique de la vitesse en profondeur (m/s)


def scene_to_px(scene: dict, w: int, h: int) -> dict:
    """Coordonnées normalisées de scene.json -> pixels de l'image analysée."""
    to = lambda pts: [[x * w, y * h] for x, y in pts]  # noqa: E731
    ref = to(scene["ref"]["points"])
    return {"zones": [{"name": z["name"], "polygon": to(z["polygon"])} for z in scene["zones"]],
            "line": to(scene["line"]), "size": (w, h), "focale_mm": scene.get("focale_mm", FOCALE_MM),
            "px_per_m": float(np.linalg.norm(np.subtract(*ref)) / scene["ref"]["metres"])}


def compute(lm: np.ndarray, fps: float, scene_px: dict) -> pd.DataFrame:
    # tronc bien vu (épaules + hanches visibles) : condition pour mesurer sa taille (vitesse en profondeur)
    tronc_vu = ~np.isnan(lm[:, 0, 0]) & (np.nan_to_num(lm[:, [11, 12, 23, 24], 3]).min(axis=1) >= 0.5)
    tronc_vu = ~binary_dilation(~tronc_vu, iterations=int(0.5 * fps))  # 0,5 s de marge autour d'une perte
    lm = fill_gaps(lm, max_gap=int(fps))  # trous jusqu'à 1 s comblés pour la trajectoire
    xy = lm[..., :2]
    detected = ~np.isnan(xy[:, 0, 0])
    hip = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    ankles = (xy[:, 27] + xy[:, 28]) / 2  # point au sol : plus juste que les hanches pour la zone (perspective)
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))

    k = max(1, int(SMOOTH_S * fps))
    def smooth(a):
        a = pd.DataFrame(a).interpolate(limit_direction="both").to_numpy().squeeze()
        return uniform_filter1d(a, k, axis=0)

    hip_s, ank_s = smooth(hip), smooth(ankles)
    dt = 1 / fps
    vel = np.gradient(hip_s, dt, axis=0)                   # px/s (x, y)
    speed_px = np.linalg.norm(vel, axis=1)
    direction = np.degrees(np.arctan2(-vel[:, 1], vel[:, 0]))  # 0° = droite, 90° = haut de l'image
    d = sh - hip
    torso_angle = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))

    # vitesse = déplacement de côté (mesuré au sol, échelle de la calibration)
    #         + déplacement en profondeur (changement de taille du tronc), combinés par Pythagore
    torso_px = median_filter(pd.Series(np.linalg.norm(d, axis=1)).interpolate(limit_direction="both")
                             .to_numpy(), 13)
    torso_px = uniform_filter1d(np.maximum(torso_px, 1.0), k)
    f_px = scene_px.get("size", (960, 0))[0] * scene_px.get("focale_mm", FOCALE_MM) / 36
    dist_cam = f_px * TORSO_M / torso_px                   # distance caméra -> personne (m)
    v_prof = np.clip(uniform_filter1d(np.gradient(dist_cam, dt), k), -V_PROF_MAX, V_PROF_MAX)
    # taille non fiable : penché / couché, ou tronc caché (porte, bord de l'image, personne perdue)
    v_prof[(smooth(torso_angle) > DEBOUT_MAX_DEG) | ~tronc_vu] = 0.0
    v_cote = vel[:, 0] / scene_px["px_per_m"]
    speed_m = np.hypot(v_cote, v_prof)
    acc_m = np.gradient(smooth(speed_m), dt)               # m/s²

    poly = scene_px["zones"][0]["polygon"] if scene_px["zones"] else None
    H_img = scene_px.get("size", (0, 1e9))[1]

    def inside(hp, ap):
        if not poly or np.isnan(ap[0]):
            return False
        if ap[1] < H_img - 1:  # pieds visibles : on teste le point au sol
            return point_in_polygon(ap[0], ap[1], poly)
        # pieds hors du cadre (personne trop près, jambes coupées en bas de l'image) :
        # on teste la partie visible du segment hanches -> pieds
        for a in np.linspace(0.5, 1.0, 8):
            x, y = hp + a * (ap - hp)
            if y < H_img and point_in_polygon(x, y, poly):
                return True
        return False

    in_zone = np.array([inside(hp, ap) for hp, ap in zip(hip_s, ank_s)])
    in_zone &= detected
    dwell = np.zeros(len(in_zone))
    for t in range(1, len(in_zone)):  # temps de séjour de la visite en cours
        dwell[t] = dwell[t - 1] + dt if in_zone[t] else 0.0

    return pd.DataFrame({
        "t": np.arange(len(lm)) / fps, "detecte": detected,
        "hip_x": hip_s[:, 0], "hip_y": hip_s[:, 1], "pied_x": ank_s[:, 0], "pied_y": ank_s[:, 1],
        "x_m": hip_s[:, 0] / scene_px["px_per_m"], "y_m": hip_s[:, 1] / scene_px["px_per_m"],
        "vitesse_px_s": speed_px, "vitesse_m_s": speed_m, "vitesse_profondeur_m_s": v_prof,
        "distance_camera_m": dist_cam, "acceleration_m_s2": acc_m,
        "direction_deg": direction, "angle_tronc": smooth(torso_angle),
        "hauteur_hanches_troncs": smooth(hip[:, 1] / torso),
        "dans_zone": in_zone, "sejour_zone_s": dwell,
    })
