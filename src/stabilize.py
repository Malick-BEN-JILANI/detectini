"""Compensation du mouvement de caméra (téléphone qui glisse ou est touché pendant le tournage).

Pour chaque image, on retrouve le DÉCOR (murs, porte, tableau) dans l'image de référence de la calibration :
  points ORB (en masquant la personne, qui bouge) -> appariement -> homographie H estimée par RANSAC.
H envoie les coordonnées de l'image courante dans celles de l'image de référence : la zone interdite,
la ligne de passage et l'échelle en mètres, définies sur l'image de référence, restent valables.
Limite : une homographie est exacte pour une rotation de caméra ou une scène plane ; pour une petite
translation, l'erreur reste faible (quelques pixels) dans une pièce vue de loin.
"""
import cv2
import numpy as np

MIN_INLIERS = 40


def frames(video, target_fps):
    """Mêmes images et même taille que extract_video (rééchantillonnage + redimensionnement)."""
    cap = cv2.VideoCapture(str(video))
    step = max(1.0, (cap.get(cv2.CAP_PROP_FPS) or target_fps) / target_fps)
    i, keep = 0, 0.0
    while True:
        if i < keep:  # image sautée : grab() avance sans convertir l'image (plus rapide que read())
            if not cap.grab():
                break
            i += 1
            continue
        ok, f = cap.read()
        if not ok:
            break
        keep += step
        if f.shape[1] > 1280:
            f = cv2.resize(f, None, fx=960 / f.shape[1], fy=960 / f.shape[1])
        yield f
        i += 1
    cap.release()


def _person_mask(shape, pts, margin=40):
    mask = np.full(shape[:2], 255, np.uint8)
    if pts is not None and not np.isnan(pts[:, 0]).all():
        x1, y1 = np.nanmin(pts[:, :2], 0) - margin
        x2, y2 = np.nanmax(pts[:, :2], 0) + margin
        mask[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
    return mask


SCALE = 0.5  # points ORB cherchés sur l'image réduite de moitié : ~3× plus rapide, précision suffisante


class Recaleur:
    """Recale une image sur l'image de référence (décor seulement, la personne est masquée)."""

    def __init__(self, ref_bgr, ref_lm):
        self.orb = cv2.ORB_create(1500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kr, self.dr = self._features(ref_bgr, ref_lm)

    def _features(self, bgr, lm):
        g = cv2.cvtColor(cv2.resize(bgr, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        pts = None if lm is None else lm[:, :2] * SCALE
        k, d = self.orb.detectAndCompute(g, _person_mask(g.shape, pts, margin=20))
        return np.float32([p.pt for p in k]) / SCALE, d  # coordonnées de l'image pleine taille

    def __call__(self, bgr, lm):
        """Homographie image -> référence, ou None si le recalage échoue (flou, occlusion)."""
        k, d = self._features(bgr, lm)
        if d is None or self.dr is None or len(k) <= MIN_INLIERS:
            return None
        m = sorted(self.bf.match(d, self.dr), key=lambda x: x.distance)[:600]
        if len(m) <= MIN_INLIERS:
            return None
        h, inl = cv2.findHomography(k[[x.queryIdx for x in m]], self.kr[[x.trainIdx for x in m]], cv2.RANSAC, 3.0)
        return None if h is None or inl.sum() < MIN_INLIERS else h


def homographies(video, fps, ref_index, lm):
    """Retourne H (T, 3, 3) : image t -> image de référence, et le taux d'images bien recalées."""
    ref = next(f for i, f in enumerate(frames(video, fps)) if i == ref_index)
    recale = Recaleur(ref, lm[ref_index])
    H = np.repeat(np.eye(3)[None], len(lm), axis=0)
    ok_count, last = 0, np.eye(3)
    for t, f in enumerate(frames(video, fps)):
        if t >= len(lm):
            break
        h = recale(f, lm[t])
        if h is None:
            h = last  # recalage impossible (flou, occlusion) : on garde le précédent
        else:
            ok_count += 1
        H[t], last = h, h
    return H, ok_count / len(lm)


def warp_points(pts_xy, h):
    """Applique l'homographie h à des points (N, 2) ; les NaN restent NaN."""
    out = np.full_like(pts_xy, np.nan)
    ok = ~np.isnan(pts_xy[:, 0])
    if ok.any():
        out[ok] = cv2.perspectiveTransform(pts_xy[ok][None].astype(np.float32), h)[0]
    return out
