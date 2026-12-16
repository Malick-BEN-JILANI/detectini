"""Rapport « Model Training and Learning Curves » (HTML autonome + figures PNG).

Appelé par train_mlp.py à chaque époque et à la fin. Peut aussi être relancé seul :
    python -m src.report                       # dernier run
    python -m src.report reports/experiments/<run_id>

Contenu : 1) courbes loss train/val  2) courbes accuracy train/val
          3) matrice de confusion    4) precision / recall / F1 par classe
          + protocole, hyperparamètres et tableau comparatif des expériences.
"""
import base64
import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports" / "experiments"
OUT_HTML = ROOT / "reports" / "rapport_entrainement.html"

C_TRAIN, C_VAL, C_BEST = "#2563eb", "#ea580c", "#16a34a"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


# ---------------------------------------------------------------- figures
def fig_curves(h: pd.DataFrame, key: str, ylabel: str, path: Path, best_epoch: int | None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(h["epoch"], h[f"train_{key}"], color=C_TRAIN, lw=2, label="Training")
    ax.plot(h["epoch"], h[f"val_{key}"], color=C_VAL, lw=2, label="Validation")
    if best_epoch:
        ax.axvline(best_epoch, color=C_BEST, ls="--", lw=1.2, label=f"meilleur modèle (époque {best_epoch})")
    ax.set_xlabel("Époque")
    ax.set_ylabel(ylabel)
    if key == "acc":
        ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    ax.set_title(f"Training {ylabel} / Validation {ylabel}", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(cm: pd.DataFrame, path: Path):
    norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0).values
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    n = len(cm)
    ax.set_xticks(range(n), cm.columns, rotation=30, ha="right")
    ax.set_yticks(range(n), cm.index)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm.values[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.55 else "#1f2937")
    fig.colorbar(im, ax=ax, fraction=0.046, label="proportion de la classe réelle")
    ax.set_title("Matrice de confusion (jeu de test)", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_class(rep: pd.DataFrame, classes: list[str], path: Path):
    r = rep.loc[classes, ["precision", "recall", "f1-score"]]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for k, (col, c) in enumerate(zip(r.columns, ["#2563eb", "#ea580c", "#16a34a"])):
        ax.bar(x + (k - 1) * 0.26, r[col], 0.26, label=col.capitalize(), color=c)
    ax.axhline(0.85, color="#6b7280", ls=":", lw=1.2, label="objectif F1 = 0,85")
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- HTML
def img(path: Path, alt: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'


def table(df: pd.DataFrame, fmt=None, index=True) -> str:
    return df.to_html(classes="tbl", border=0, index=index, float_format=fmt, escape=True)


def analysis(h, cm, rep, classes, best_epoch) -> list[str]:
    """Lecture automatique des résultats (à reprendre et compléter dans le rapport)."""
    notes = []
    last = h.iloc[-1]
    gap = last["train_acc"] - last["val_acc"]
    if gap > 0.10:
        notes.append(f"Écart train/val de {gap:.0%} en accuracy à la dernière époque : <b>surapprentissage</b> "
                     f"(le modèle mémorise le train). L'early stopping garde le modèle de l'époque {best_epoch}.")
    elif gap < -0.02:
        notes.append("La validation est meilleure que le train : effet normal du dropout (actif seulement "
                     "à l'entraînement) et/ou jeu de validation plus facile.")
    else:
        notes.append(f"Écart train/val faible ({gap:.0%}) : pas de surapprentissage marqué.")
    if cm is not None:
        f1 = rep.loc[classes, "f1-score"]
        notes.append(f"Meilleure classe : <b>{f1.idxmax()}</b> (F1 = {f1.max():.2f}) ; "
                     f"plus difficile : <b>{f1.idxmin()}</b> (F1 = {f1.min():.2f}).")
        off = cm.values.copy()
        np.fill_diagonal(off, 0)
        if off.sum():
            i, j = np.unravel_index(off.argmax(), off.shape)
            notes.append(f"Confusion principale : <b>{classes[i]} → {classes[j]}</b> "
                         f"({off[i, j]} séquences sur {cm.values[i].sum()}).")
        below = [c for c in classes if f1[c] < 0.85]
        notes.append("Toutes les classes atteignent l'objectif F1 ≥ 0,85." if not below else
                     f"Sous l'objectif F1 ≥ 0,85 : {', '.join(below)} — à analyser (données, détection MediaPipe).")
        if f1.mean() > 0.97:
            notes.append(
                "<b>Score à interpréter avec prudence (biais de jeu de données).</b> Chaque classe provient d'une "
                "source unique : chute = UR Fall Detection (caméra, angle et résolution propres), marche / course / "
                "immobile = KTH. Le modèle peut apprendre à reconnaître la <i>source</i> plutôt que le mouvement. "
                "De plus, « immobile » provient de l'action KTH <i>handwaving</i> (bras en mouvement), facilement "
                "séparable. Le découpage par vidéo évite la fuite directe, mais une même personne KTH peut figurer "
                "dans le train et le test (scénarios d1–d4). <b>Validation indispensable</b> : tester le modèle sur "
                "des vidéos filmées par l'équipe (autre caméra, autres personnes) et sur les activités normales "
                "d'URFD (ADL) pour mesurer la généralisation réelle.")
    return notes


CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--bg:#fff;--card:#f9fafb;--accent:#2563eb}
@media (prefers-color-scheme:dark){:root{--ink:#e5e7eb;--muted:#9ca3af;--line:#374151;--bg:#111827;--card:#1f2937}
 img{background:#fff;border-radius:6px}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:18px 0 6px}.muted{color:var(--muted)}
.status{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px;font-weight:600;background:#fef3c7;color:#92400e}
.status.done{background:#dcfce7;color:#166534}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:22px}.kpi span{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
figure img{width:100%;display:block}figcaption{font-size:13px;color:var(--muted);margin-top:6px}
.tbl{border-collapse:collapse;font-size:13px;margin:6px 0;font-variant-numeric:tabular-nums}
.tbl th,.tbl td{border-bottom:1px solid var(--line);padding:5px 10px;text-align:right}
.tbl th:first-child,.tbl td:first-child{text-align:left}.wrap{overflow-x:auto}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;font-size:12px;overflow-x:auto}
ul.notes li{margin:4px 0}
"""


def build_report(run_dir: Path, status: str = "terminé") -> Path:
    run_dir = Path(run_dir)
    figs = run_dir / "figures"
    figs.mkdir(exist_ok=True)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    h = pd.read_csv(run_dir / "history.csv")
    done = (run_dir / "metrics.json").exists() and status == "terminé"
    best_epoch = int(h["val_loss"].idxmin()) + 1

    fig_curves(h, "loss", "Loss", figs / "loss.png", best_epoch)
    fig_curves(h, "acc", "Accuracy", figs / "accuracy.png", best_epoch)

    cm = rep = None
    if done:
        m = json.loads((run_dir / "metrics.json").read_text())
        cm = pd.read_csv(run_dir / "confusion_matrix.csv", index_col=0)
        rep = pd.read_csv(run_dir / "classification_report.csv", index_col=0)
        fig_confusion(cm, figs / "confusion_matrix.png")
        fig_per_class(rep, classes, figs / "per_class.png")

    b = h.iloc[best_epoch - 1]
    kpis = [("Époques", f"{len(h)}"), ("Meilleure époque", f"{best_epoch}"),
            ("Val loss (min)", f"{b['val_loss']:.3f}"), ("Val accuracy", f"{b['val_acc']:.1%}"),
            ("Val F1 macro", f"{b['val_f1']:.3f}"), ("Paramètres", f"{cfg['n_params']:,}".replace(",", " "))]
    if done:
        kpis += [("Test accuracy", f"{m['test_acc']:.1%}"), ("Test F1 macro", f"{m['test_f1_macro']:.3f}")]

    split_seq = pd.DataFrame(cfg["split_sequences"]).reindex(index=classes, columns=["train", "val", "test"])
    split_vid = pd.DataFrame(cfg["split_videos"]).reindex(index=classes, columns=["train", "val", "test"])
    split = split_seq.astype(str) + " séq. / " + split_vid.astype(str) + " vid."
    hp = pd.DataFrame({"valeur": {
        "Couches cachées": " → ".join(map(str, cfg["hidden"])), "Dropout": cfg["dropout"],
        "Optimiseur": f"Adam (lr = {cfg['lr']}, weight decay = {cfg['weight_decay']})",
        "Batch size": cfg["batch"], "Époques max / patience": f"{cfg['epochs']} / {cfg['patience']}",
        "Fonction de perte": "Cross-entropy pondérée", "Poids de classe": ", ".join(
            f"{c} {w}" for c, w in zip(classes, cfg["class_weights"])), "Graine aléatoire": cfg["seed"]}})

    refresh = "" if done else '<meta http-equiv="refresh" content="5">'
    s = [f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>Model Training and Learning Curves — MLP mouvements</title><style>{CSS}</style></head><body><main>
<p class="muted">Projet 2 · Analyse cinématique des flux humains · WP5</p>
<h1>Model Training and Learning Curves</h1>
<p class="muted">MLP from scratch · classification de séquences de squelettes (30 images × 33 points) en
{len(classes)} classes : {", ".join(classes)}</p>
<p><span class="status {'done' if done else ''}">{html.escape(status)}</span>
<span class="muted"> · run <code>{cfg['run_id']}</code></span></p>
<div class="kpis">{''.join(f'<div class="kpi"><span>{k}</span><b>{v}</b></div>' for k, v in kpis)}</div>

<h2>1. Données et protocole</h2>
<p>Séquences de 30 images extraites par MediaPipe (33 points, coordonnées x, y), centrées sur les hanches et
mises à l'échelle par la taille du tronc, puis aplaties en un vecteur de {30 * 33 * 2} valeurs et standardisées
(moyenne et écart-type calculés sur le train uniquement). Le découpage train / validation / test (70 / 15 / 15 %)
est fait <b>par groupe</b> et par classe : une personne KTH, une vidéo URFD ou une de nos vidéos n'apparaît jamais
dans deux ensembles. Nos vidéos sont coupées dans le temps (début = train, puis validation, fin = test).</p>
<div class="wrap">{table(split)}</div>
<h3>Hyperparamètres</h3><div class="wrap">{table(hp)}</div>
<h3>Architecture</h3><pre>{html.escape(cfg['architecture'])}</pre>

<h2>2. Learning curves</h2>
<div class="grid">
<figure>{img(figs / 'loss.png', 'Courbe loss')}<figcaption><b>Training Loss / Validation Loss.</b>
La loss doit diminuer sur les deux courbes ; si la validation remonte pendant que le train baisse, le modèle
surapprend.</figcaption></figure>
<figure>{img(figs / 'accuracy.png', 'Courbe accuracy')}<figcaption><b>Training Accuracy / Validation Accuracy.</b>
Proportion de séquences bien classées à chaque époque.</figcaption></figure>
</div>
<details><summary class="muted">Training history (tableau complet)</summary><div class="wrap">
{table(h.set_index('epoch'), fmt=lambda v: f'{v:.4f}')}</div></details>
"""]
    if done:
        s.append(f"""
<h2>3. Matrice de confusion</h2>
<div class="grid"><figure>{img(figs / 'confusion_matrix.png', 'Matrice de confusion')}
<figcaption>Lignes = classe réelle, colonnes = classe prédite. Diagonale = bonnes prédictions.
Chaque case : nombre de séquences et pourcentage de la classe réelle.</figcaption></figure></div>

<h2>4. Precision, Recall et F1-score</h2>
<div class="grid"><figure>{img(figs / 'per_class.png', 'Scores par classe')}
<figcaption>Precision = parmi les prédictions d'une classe, part correcte · Recall = parmi les vraies
séquences d'une classe, part retrouvée · F1 = moyenne harmonique des deux.</figcaption></figure>
<div class="wrap">{table(rep.rename(columns={'f1-score': 'F1', 'support': 'support'}), fmt=lambda v: f'{v:.3f}')}</div></div>

{('<h3>Score de test par source de données</h3><p>KTH et URFD = jeux publics ; moi = vidéos filmées par '
  "l'équipe (autre caméra, autre angle). L'écart entre les sources mesure la capacité de généralisation.</p>"
  '<div class="wrap">' + table(pd.read_csv(run_dir / 'test_par_source.csv'), index=False) + '</div>')
 if (run_dir / 'test_par_source.csv').exists() else ''}

<h2>5. Analyse</h2><ul class="notes">{''.join(f'<li>{n}</li>' for n in analysis(h, cm, rep, classes, best_epoch))}</ul>
""")
    else:
        s.append('<h2>3–4. Évaluation sur le jeu de test</h2><p class="muted">Disponible à la fin de '
                 "l'entraînement (matrice de confusion, precision, recall, F1).</p>"
                 f'<ul class="notes">{"".join(f"<li>{n}</li>" for n in analysis(h, None, None, classes, best_epoch))}</ul>')

    runs = EXP / "runs.csv"
    if runs.exists():
        r = pd.read_csv(runs).set_index("run_id")
        s.append(f"""<h2>6. Experiment tracking</h2>
<p>Toutes les expériences lancées, pour comparer les configurations (le meilleur F1 de test est retenu).</p>
<div class="wrap">{table(r)}</div>""")
    s.append("</main></body></html>")

    page = "\n".join(s)
    (run_dir / "rapport.html").write_text(page, encoding="utf-8")
    OUT_HTML.write_text(page, encoding="utf-8")
    return OUT_HTML


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else max(p for p in EXP.iterdir() if p.is_dir())
    print(build_report(target))
