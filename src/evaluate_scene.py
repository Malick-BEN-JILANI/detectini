"""Évaluation d'un scénario contre la vérité terrain notée par l'équipe (WP4 / WP5, §7 du cahier des charges).

    python -m src.evaluate_scene data\\raw\\scenarios\\IMG_9795.mov

Vérité terrain : data/raw/scenarios/<video>_verite.csv  (type, debut_s, fin_s, valeur)
  types : intrusion, stationnement, course, chute (intervalles) · entree, sortie (instants)
          vitesse_marche, vitesse_course (intervalle chronométré, valeur = distance en m)
Résultats : reports/scenarios/<video>/evaluation.csv
  - événements : détecté ou non (tolérance ±2 s), faux positifs par minute
  - intrusion : rappel temporel (part de la durée réelle couverte)
  - vitesse : estimée vs réelle (distance / temps chronométré), erreur absolue
  - mouvement : accuracy image par image des RÈGLES et du MLP sur les intervalles connus
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 2.0  # tolérance (s) pour associer un événement détecté à un événement réel
EVENT = {"intrusion": "intrusion_debut", "stationnement": "stationnement", "course": "course",
         "chute": "chute", "entree": "entree", "sortie": "sortie"}
ETAT = {"stationnement": "immobile", "course": "course", "chute": "chute"}


def main():
    video = Path(sys.argv[1])
    out = ROOT / "reports" / "scenarios" / video.stem
    gt = pd.read_csv(video.with_name(f"{video.stem}_verite.csv"))
    j = pd.read_csv(out / "journal_evenements.csv")
    k = pd.read_csv(out / "cinematique.csv")
    duree_min = k.t.iloc[-1] / 60
    rows = []

    # --- événements : détecté dans [début - TOL, fin + TOL] ?
    used = set()
    for g in gt[gt.type.isin(EVENT)].itertuples():
        hits = j[(j.evenement == EVENT[g.type]) & (j.t_s >= g.debut_s - TOL) & (j.t_s <= g.fin_s + TOL)]
        used |= set(hits.index)
        rows.append({"critere": f"{g.type} {g.debut_s:g}–{g.fin_s:g}s", "attendu": "détecté",
                     "obtenu": f"oui ({hits.t_s.iloc[0]:.1f}s)" if len(hits) else "NON",
                     "score": 1.0 if len(hits) else 0.0})
    fp = j[j.evenement.isin(EVENT.values()) & ~j.index.isin(used)]
    rows.append({"critere": "faux positifs (événements sans vérité terrain)", "attendu": "0",
                 "obtenu": f"{len(fp)} ({len(fp) / duree_min:.1f} / min) : " + ", ".join(
                     f"{e.evenement}@{e.t_s:.0f}s" for e in fp.itertuples()), "score": np.nan})

    # --- intrusion : rappel temporel
    for g in gt[gt.type == "intrusion"].itertuples():
        m = (k.t >= g.debut_s) & (k.t <= g.fin_s)
        rows.append({"critere": f"intrusion {g.debut_s:g}–{g.fin_s:g}s : durée couverte", "attendu": "≥ 90 %",
                     "obtenu": f"{k.dans_zone[m].mean():.0%}", "score": k.dans_zone[m].mean()})

    # --- vitesse : moyenne estimée sur l'intervalle chronométré vs distance / temps
    for g in gt[gt.type.str.startswith("vitesse")].itertuples():
        m = (k.t >= g.debut_s) & (k.t <= g.fin_s)
        reel = g.valeur / (g.fin_s - g.debut_s)
        est = k.vitesse_m_s[m].mean()
        rows.append({"critere": f"{g.type} ({g.valeur:g} m en {g.fin_s - g.debut_s:.2f} s)",
                     "attendu": f"{reel:.2f} m/s", "obtenu": f"{est:.2f} m/s (erreur {abs(est - reel):.2f} m/s, "
                     f"{abs(est - reel) / reel:.0%})", "score": np.nan})

    # --- état de mouvement : règles vs MLP sur les intervalles connus
    for g in gt[gt.type.isin(ETAT)].itertuples():
        m = (k.t >= g.debut_s) & (k.t <= g.fin_s)
        for who in ("regles", "mlp"):
            acc = (k[f"etat_{who}"][m] == ETAT[g.type]).mean()
            rows.append({"critere": f"état « {ETAT[g.type]} » {g.debut_s:g}–{g.fin_s:g}s — {who.upper()}",
                         "attendu": "100 %", "obtenu": f"{acc:.0%} des images", "score": acc})

    # --- niveau ÉVÉNEMENT pour le MLP : a-t-il signalé la course / la chute ? fausses alertes de chute ?
    def episodes(mask):
        m = np.concatenate([[0], mask.astype(int), [0]])
        return list(zip(np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]))

    for g in gt[gt.type.isin(["course", "chute"])].itertuples():
        m = (k.t >= g.debut_s - TOL) & (k.t <= g.fin_s + TOL)
        hit = (k.etat_mlp[m] == g.type).any()
        rows.append({"critere": f"{g.type} {g.debut_s:g}–{g.fin_s:g}s détecté — MLP", "attendu": "détecté",
                     "obtenu": "oui" if hit else "NON", "score": float(hit)})
    chute_gt = np.zeros(len(k), bool)
    for g in gt[gt.type == "chute"].itertuples():
        chute_gt |= ((k.t >= g.debut_s - TOL) & (k.t <= g.fin_s + TOL)).to_numpy()
    fa = [e for e in episodes((k.etat_mlp == "chute").to_numpy() & ~chute_gt) if e[1] - e[0] >= 5]
    rows.append({"critere": "fausses alertes de chute — MLP", "attendu": "0",
                 "obtenu": f"{len(fa)} ({len(fa) / duree_min:.1f} / min)" + (" : " + ", ".join(
                     f"{k.t[a]:.0f}s" for a, _ in fa) if fa else ""), "score": np.nan})

    res = pd.DataFrame(rows)
    res.to_csv(out / "evaluation.csv", index=False)
    pd.set_option("display.max_colwidth", 90)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
