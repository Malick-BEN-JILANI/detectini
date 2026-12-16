"""Augmentation de données sur les squelettes (sans filmer) — appliquée au JEU D'ENTRAÎNEMENT seulement.

Une séquence normalisée (30, 33, 2) est centrée sur les hanches : on peut la transformer
sans changer l'action qu'elle représente.
  - miroir      : x -> -x et échange gauche / droite (une chute vers la gauche devient une chute vers la droite)
  - rotation    : ± 10° (caméra un peu penchée)
  - échelle     : ± 10 % (personne un peu plus près / plus loin)
  - bruit       : petit tremblement des points (imprécision de MediaPipe)
Val et test ne sont JAMAIS augmentés : le score reste mesuré sur de vraies séquences.
"""
import numpy as np

# Paires de points gauche / droite de MediaPipe Pose (nez = 0 reste au centre)
PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
         (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
SWAP = np.arange(33)
for a, b in PAIRS:
    SWAP[a], SWAP[b] = b, a


def mirror(seq: np.ndarray) -> np.ndarray:
    """(T, 33, 2) -> image miroir horizontale."""
    out = seq[:, SWAP].copy()
    out[..., 0] *= -1
    return out


def jitter(seq: np.ndarray, rng, angle=10, scale=0.10, noise=0.02) -> np.ndarray:
    """Petite rotation + changement d'échelle + bruit gaussien."""
    th = np.radians(rng.uniform(-angle, angle))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
    s = rng.uniform(1 - scale, 1 + scale)
    return (seq @ R.T * s + rng.normal(0, noise, seq.shape)).astype(np.float32)


def augment(X: np.ndarray, y: np.ndarray, rng, copies: int = 2):
    """Retourne (X_aug, y_aug) : pour chaque séquence, 1 miroir + `copies` versions bruitées
    (de l'original ou du miroir, au hasard)."""
    xs, ys = [], []
    for seq, lab in zip(X, y):
        m = mirror(seq)
        xs.append(m)
        ys.append(lab)
        for _ in range(copies):
            xs.append(jitter(m if rng.random() < 0.5 else seq, rng))
            ys.append(lab)
    return np.stack(xs), np.array(ys)
