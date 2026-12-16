"""WP4 — Détection d'événements par RÈGLES (seuils + machine à états), à comparer au MLP (WP5).

Événements produits (journal CSV : horodatage, type, détail) :
  intrusion_debut / intrusion_fin   pieds dans la zone interdite (≥ 0,5 s pour éviter le scintillement)
  stationnement                     immobile (< 0,25 m/s) plus de T secondes au même endroit
  course                            vitesse > 2,2 m/s pendant ≥ 0,5 s
  chute                             tronc debout (< 20°) -> incliné (> 45°) en < 1,5 s ET hanches qui descendent
  entree / sortie                   franchissement de la ligne de passage (sens donné par le côté)
Chaque image reçoit aussi un état de mouvement par règles : immobile / marche / course / chute.
"""
import numpy as np
import pandas as pd

SEUILS = {"immobile_m_s": 0.25, "course_m_s": 2.2, "stationnement_s": 10.0, "min_duree_s": 0.5, "marche_min_m_s": 0.5,
          "chute_angle": 45, "debout_angle": 20, "chute_fenetre_s": 1.5, "chute_descente_troncs": 0.4}


def _side(p, a, b):
    """Signe du produit vectoriel : de quel côté de la ligne (a, b) se trouve le point p."""
    return np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _segments_cross(p, q, a, b, marge=0.0):
    """Le trajet p -> q coupe-t-il le segment [a, b] ? (paramètre u le long de la porte dans [0, 1],
    élargi de `marge` de chaque côté pour tolérer l'imprécision du clic et des pieds)."""
    p, q, a, b = (np.asarray(v, float) for v in (p, q, a, b))
    r, s = q - p, b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return False
    w = a - p
    tt = (w[0] * s[1] - w[1] * s[0]) / den   # position sur le trajet
    u = (w[0] * r[1] - w[1] * r[0]) / den    # position sur la porte
    return -0.5 <= tt <= 1.5 and -marge <= u <= 1 + marge


def _close(mask, gap):
    """Comble les interruptions de moins de `gap` images (une jambe qui sort 0,3 s de la zone
    ne doit pas produire « fin d'intrusion » puis « nouvelle intrusion »)."""
    mask = np.asarray(mask, bool).copy()
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and b - a < gap:
            mask[a:b] = True
    return mask


def _runs(mask):
    """Intervalles [début, fin) où mask est vrai."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fusion(etat_mlp, etat_regles, k: pd.DataFrame, fps: float, min_s=0.4, angle_min=45, seuils: dict = SEUILS):
    """Combinaison MLP + règles : le MLP décide du mouvement, les mesures physiques le corrigent.
      chute  : gardée seulement si elle dure ≥ min_s ET que le tronc dépasse angle_min° dans la seconde autour
               (sinon on reprend l'état des règles)
      course : imposée quand la vitesse dépasse le seuil de course ≥ 0,5 s (ex. course face à la caméra, que
               le MLP, entraîné surtout de profil, prend pour une marche)
      marche : imposée quand le MLP dit « immobile » alors que la vitesse dépasse 0,5 m/s ≥ 0,5 s (marche face
               à la caméra : le squelette avance à peine dans l'image, seule sa taille change)"""
    out = np.asarray(etat_mlp, dtype=object).copy()
    regles = np.asarray(etat_regles, dtype=object)
    ang = k.angle_tronc.to_numpy()
    v = k.vitesse_m_s.to_numpy()
    for a, b in _runs(out == "chute"):
        autour = ang[max(0, a - int(fps)):min(len(ang), b + int(fps))]
        if (b - a) < min_s * fps or np.nanmax(autour, initial=0) < angle_min:
            out[a:b] = regles[a:b]
    for a, b in _runs(v > seuils["marche_min_m_s"]):  # « immobile » alors que la personne avance (face caméra)
        if b - a >= seuils["min_duree_s"] * fps:
            m = out[a:b] == "immobile"
            out[a:b][m] = "marche"
    for a, b in _runs(v > seuils["course_m_s"]):
        if b - a >= seuils["min_duree_s"] * fps:
            m = np.isin(out[a:b], ["marche", "immobile", ""])
            out[a:b][m] = "course"
    return out


def detect(k: pd.DataFrame, fps: float, scene_px: dict, seuils: dict = SEUILS):
    s = seuils
    n = len(k)
    ev = []
    min_n = int(s["min_duree_s"] * fps)

    # --- état de mouvement par règles (image par image)
    etat = np.where(k.vitesse_m_s < s["immobile_m_s"], "immobile",
                    np.where(k.vitesse_m_s > s["course_m_s"], "course", "marche")).astype(object)

    # --- chute
    ang, hy = k.angle_tronc.to_numpy(), k.hauteur_hanches_troncs.to_numpy()
    w = int(s["chute_fenetre_s"] * fps)
    t = 0
    while t < n:
        a, b = max(0, t - int(1.0 * fps)), min(n - 1, t + int(0.6 * fps))
        if (ang[t] > s["chute_angle"] and ang[max(0, t - w):t].min(initial=90) < s["debout_angle"]
                and hy[b] - hy[a] > s["chute_descente_troncs"]):
            ev.append((k.t[t], "chute", f"tronc {ang[t]:.0f}°"))
            etat[a:b] = "chute"
            t += w
        else:
            t += 1

    # --- intrusion (avec durée minimale)
    for a, b in _runs(_close(k.dans_zone.to_numpy(), int(1.0 * fps))):
        if b - a >= min_n:
            ev.append((k.t[a], "intrusion_debut", "zone_interdite"))
            ev.append((k.t[b - 1], "intrusion_fin", f"durée {(b - a) / fps:.1f} s"))

    # --- course
    for a, b in _runs((k.vitesse_m_s > s["course_m_s"]).to_numpy()):
        if b - a >= min_n:
            ev.append((k.t[a], "course", f"vitesse max {k.vitesse_m_s[a:b].max():.1f} m/s"))

    # --- stationnement (flânerie)
    for a, b in _runs((k.vitesse_m_s < s["immobile_m_s"]).to_numpy() & k.detecte.to_numpy()):
        if (b - a) / fps >= s["stationnement_s"]:
            ev.append((k.t[a] + s["stationnement_s"], "stationnement", f"immobile {(b - a) / fps:.0f} s"))

    # --- comptage entrées / sorties (franchissement de la ligne par les pieds)
    # Un passage compte seulement si le trajet des pieds COUPE LE SEGMENT de la porte (pas son prolongement)
    la, lb = scene_px["line"]
    sides = np.array([_side((x, y), la, lb) if not np.isnan(x) else 0 for x, y in zip(k.pied_x, k.pied_y)])
    last, last_t, entrees, sorties = 0, None, 0, 0
    stable = max(1, int(0.3 * fps))  # hystérésis : le nouveau côté doit tenir 0,3 s (anti-scintillement)
    for t in range(n):
        if sides[t] == 0 or (t + stable <= n and not (sides[t:t + stable] == sides[t]).all()):
            continue
        crossed = last and sides[t] != last and _segments_cross(
            (k.pied_x[last_t], k.pied_y[last_t]), (k.pied_x[t], k.pied_y[t]), la, lb, marge=0.25)
        if last and sides[t] != last and not crossed:
            last, last_t = sides[t], t  # changement de côté en dehors de la porte : ignoré
            continue
        last_t = t
        if crossed:
            # sens conventionnel : passage du côté négatif au positif = entrée (inverser si besoin)
            if sides[t] > 0:
                entrees += 1
                ev.append((k.t[t], "entree", f"total entrées {entrees}"))
            else:
                sorties += 1
                ev.append((k.t[t], "sortie", f"total sorties {sorties}"))
        last = sides[t]

    journal = pd.DataFrame(ev, columns=["t_s", "evenement", "detail"]).sort_values("t_s").reset_index(drop=True)
    journal["horodatage"] = journal.t_s.map(lambda x: f"{int(x // 60):02d}:{x % 60:05.2f}")
    return journal[["horodatage", "t_s", "evenement", "detail"]], etat, {"entrees": entrees, "sorties": sorties}
