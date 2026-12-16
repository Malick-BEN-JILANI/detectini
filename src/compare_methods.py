"""WP5 — Comparaison RÈGLES (seuils, WP4) vs MLP (apprentissage, WP5) sur les vidéos de scénario.

    python -m src.compare_methods            # toutes les vidéos qui ont un fichier <video>_verite.csv

Prérequis : python -m src.analyze_scene <video>  (produit cinematique.csv avec etat_regles et etat_mlp).
Les deux méthodes sont jugées avec EXACTEMENT les mêmes critères, sur les intervalles de la vérité terrain :
  - état image par image : part des images bien classées (marche, course, immobile, chute)
  - événement détecté   : la méthode signale-t-elle la course / la chute (tolérance ± 2 s) ? avec quel délai ?
  - fausses alertes      : épisodes de chute (≥ 0,2 s) ou de course (≥ 0,5 s) en dehors de la vérité terrain
Sorties : reports/comparaison/comparaison.csv, comparaison.png, chronologie_<video>.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCEN = ROOT / "data" / "raw" / "scenarios"
OUT = ROOT / "reports" / "comparaison"
FPS, TOL = 25, 2.0
# type de la vérité terrain -> état de mouvement attendu
GT_ETAT = {"vitesse_marche": "marche", "course": "course", "vitesse_course": "course",
           "stationnement": "immobile", "chute": "chute"}
MIN_EPISODE = {"chute": int(0.2 * FPS), "course": int(0.5 * FPS)}
METHODES = {"regles": ("Règles", "#257de0"), "mlp": ("MLP", "#f47230"),
            "fusion": ("Fusion (MLP + angle du tronc)", "#00b894")}
ETAT_COL = {"marche": "#257de0", "course": "#f47230", "immobile": "#00b894", "chute": "#ec4647", "": "#e5e5e5"}


def episodes(mask):
    m = np.concatenate([[0], np.asarray(mask, int), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def evaluer(video):
    k = pd.read_csv(ROOT / "reports" / "scenarios" / video / "cinematique.csv", keep_default_na=False)
    gt = pd.read_csv(SCEN / f"{video}_verite.csv")
    t = k.t.astype(float).to_numpy()
    duree_min = t[-1] / 60
    attendu = np.full(len(k), "", dtype=object)
    for g in gt[gt.type.isin(GT_ETAT)].itertuples():
        attendu[(t >= g.debut_s) & (t <= g.fin_s)] = GT_ETAT[g.type]

    rows = []
    for meth in METHODES:
        pred = k[f"etat_{meth}"].astype(str).to_numpy()
        # 1. état image par image
        for etat in ("marche", "course", "immobile", "chute"):
            m = attendu == etat
            if m.any():
                rows.append({"video": video, "methode": meth, "critere": f"état {etat}",
                             "valeur": (pred[m] == etat).mean(), "unite": "part des images"})
        m = attendu != ""
        if m.any():
            rows.append({"video": video, "methode": meth, "critere": "état (toutes classes)",
                         "valeur": (pred[m] == attendu[m]).mean(), "unite": "part des images"})
        # 2. événements course / chute : détecté ? délai ?  3. fausses alertes
        for etat in ("course", "chute"):
            zone_gt = np.zeros(len(k), bool)
            for g in gt[gt.type.isin([x for x, e in GT_ETAT.items() if e == etat])].itertuples():
                zone_gt |= (t >= g.debut_s - TOL) & (t <= g.fin_s + TOL)
            eps = [e for e in episodes(pred == etat) if e[1] - e[0] >= MIN_EPISODE[etat]]
            for g in gt[gt.type == etat].itertuples():
                hits = [a for a, b in eps if t[a] <= g.fin_s + TOL and t[b - 1] >= g.debut_s - TOL]
                rows.append({"video": video, "methode": meth, "critere": f"{etat} détectée",
                             "valeur": float(bool(hits)), "unite": "1 = oui"})
                if hits:
                    rows.append({"video": video, "methode": meth, "critere": f"délai de détection {etat}",
                                 "valeur": max(0.0, t[hits[0]] - g.debut_s), "unite": "s"})
            fa = [e for e in eps if not zone_gt[e[0]:e[1]].any()]
            rows.append({"video": video, "methode": meth, "critere": f"fausses alertes {etat}",
                         "valeur": len(fa) / duree_min, "unite": "par minute"})
    return pd.DataFrame(rows), k, attendu


def chronologie(video, k, attendu):
    fig, ax = plt.subplots(figsize=(12, 3.0))
    t = k.t.astype(float).to_numpy()
    lignes = [("Vérité terrain", attendu)] + [(nom.split(" (")[0], k[f"etat_{m}"].astype(str).to_numpy())
                                              for m, (nom, _) in METHODES.items()]
    for y, (nom, lab) in enumerate(lignes[::-1]):
        # segments de même état
        change = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, len(lab)]
        for a, b in zip(change[:-1], change[1:]):
            ax.barh(y, t[b - 1] - t[a] + 1 / FPS, left=t[a], height=0.7, color=ETAT_COL.get(lab[a], "#e5e5e5"),
                    edgecolor="none")
    ax.set_yticks(range(len(lignes)), [n for n, _ in lignes[::-1]])
    ax.set_xlabel("temps (s)")
    ax.set_xlim(0, t[-1])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for e, c in ETAT_COL.items() if e]
    ax.legend(handles, [e for e in ETAT_COL if e], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.32),
              frameon=False)
    ax.set_title(f"{video} : état de mouvement image par image (gris = non annoté / pas de prédiction)",
                 loc="left", fontsize=10, pad=28)
    fig.tight_layout()
    fig.savefig(OUT / f"chronologie_{video}.png", dpi=130)
    plt.close(fig)


def figure(res):
    etats = ["marche", "course", "immobile", "chute"]
    acc = res[res.critere.str.startswith("état ") & ~res.critere.str.contains("toutes")]
    acc = acc.assign(etat=acc.critere.str[5:]).groupby(["methode", "etat"]).valeur.mean()
    fa = res[res.critere.str.startswith("fausses")].groupby(["methode", "critere"]).valeur.mean()

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    n = len(METHODES)
    x, wd = np.arange(len(etats)), 0.8 / n
    for i, (meth, (nom, col)) in enumerate(METHODES.items()):
        dx = (i - (n - 1) / 2) * wd
        v = [acc.get((meth, e), np.nan) * 100 for e in etats]
        bars = axs[0].bar(x + dx, v, wd - 0.02, color=col, label=nom)
        axs[0].bar_label(bars, fmt="%.0f %%", fontsize=8, color="#191919", padding=2)
        f = [fa.get((meth, f"fausses alertes {e}"), np.nan) for e in ("course", "chute")]
        bars = axs[1].bar(np.arange(2) + dx, f, wd - 0.02, color=col, label=nom)
        axs[1].bar_label(bars, fmt="%.1f", fontsize=8, color="#191919", padding=2)
    axs[0].set_xticks(x, etats)
    axs[0].set_ylim(0, 125)
    axs[0].set_ylabel("images bien classées (%)")
    axs[0].set_title("Reconnaissance de l'état (moyenne des scénarios)", loc="left", fontsize=10)
    axs[1].set_xticks(range(2), ["course", "chute"])
    axs[1].set_ylabel("fausses alertes / minute")
    axs[1].set_title("Fausses alertes (plus bas = mieux)", loc="left", fontsize=10)
    for a in axs:
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "comparaison.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # seulement les vidéos analysées dont la vérité terrain est remplie (sinon tout compterait comme fausse alerte)
    videos = sorted(p.name[:-len("_verite.csv")] for p in SCEN.glob("*_verite.csv")
                    if (ROOT / "reports" / "scenarios" / p.name[:-len("_verite.csv")] / "cinematique.csv").exists()
                    and len(pd.read_csv(p)) > 0)
    res = []
    for v in videos:
        r, k, attendu = evaluer(v)
        chronologie(v, k, attendu)
        res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.round(3).to_csv(OUT / "comparaison.csv", index=False)
    figure(res)

    tab = res.pivot_table(index=["critere", "unite"], columns=["video", "methode"], values="valeur", sort=False)
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string())
    print(f"\nRésultats : {OUT}")


if __name__ == "__main__":
    main()
