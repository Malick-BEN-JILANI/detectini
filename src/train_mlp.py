"""WP5 — Entraînement du MLP from scratch (PyTorch) avec suivi d'expérience.

    python -m src.train_mlp                         # configuration par défaut
    python -m src.train_mlp --hidden 512 256 --dropout 0.4 --lr 5e-4 --name mlp_large

À chaque époque, le rapport reports/rapport_entrainement.html est régénéré
(courbes loss + accuracy) : l'ouvrir dans le navigateur pour suivre l'entraînement en direct.
À la fin : évaluation sur le jeu de test (matrice de confusion, precision / recall / F1),
poids du modèle, et ajout de l'expérience au tableau comparatif reports/experiments/runs.csv.
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.augment import augment
from src.report import build_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sequences.npz"
EXP = ROOT / "reports" / "experiments"


# ---------------------------------------------------------------- données
def source_of(video: str) -> str:
    name = video.split("/")[-1]
    return "moi" if name.startswith("moi_") else "urfd" if name.startswith("urfd_") else "kth"


def group_of(video: str) -> str:
    """Groupe qui ne doit JAMAIS être coupé entre train / val / test :
    KTH -> la personne (person01..25 filmée dans 4 scénarios), sinon la vidéo."""
    name = video.split("/")[-1]
    m = re.match(r"kth_(person\d+)_", name)
    return m.group(1) if m else name


def split_by_video(y, videos, seed=42, ratios=(0.70, 0.15, 0.15)):
    """Découpage train / val / test par GROUPE (personne KTH, vidéo) et par classe (stratifié).
    Nos clips (moi_<video>_<ensemble>_NN) gardent l'ensemble fixé au découpage temporel."""
    rng = np.random.default_rng(seed)
    split = np.empty(len(y), dtype=object)
    groups = np.array([group_of(v) for v in videos])
    for c in np.unique(y):
        gs = np.unique(groups[(y == c) & (np.char.find(videos.astype(str), "/moi_") < 0)])
        rng.shuffle(gs)
        n_tr = int(round(ratios[0] * len(gs)))
        n_va = int(round(ratios[1] * len(gs)))
        for part, g in (("train", gs[:n_tr]), ("val", gs[n_tr:n_tr + n_va]), ("test", gs[n_tr + n_va:])):
            split[(y == c) & np.isin(groups, g)] = part
    for i, v in enumerate(videos):
        m = re.search(r"/moi_.+_(train|val|test)_\d+\.\w+$", v)
        if m:
            split[i] = m.group(1)
    return split


# ---------------------------------------------------------------- modèle
class MLP(nn.Module):
    """Perceptron multicouche : entrée aplatie (30 × 33 × 2 = 1980) -> couches cachées -> 4 classes."""

    def __init__(self, n_in, hidden, n_out, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))  # logits ; le softmax est inclus dans CrossEntropyLoss
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, trues = 0.0, [], []
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            preds.append(logits.argmax(1))
            trues.append(yb)
    p, t = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return total_loss / len(t), accuracy_score(t, p), f1_score(t, p, average="macro"), p, t


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mlp")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10, help="early stopping sur la val loss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augment", action="store_true", help="augmenter chutes + nos vidéos (train seulement)")
    ap.add_argument("--aug-copies", type=int, default=2, help="versions bruitées par séquence (+1 miroir)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{args.name}"
    run_dir = EXP / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA, allow_pickle=True)
    X, y, videos, classes = d["X"], d["y"], d["video"], list(d["classes"])
    split = split_by_video(y, videos, seed=args.seed)
    n_aug = 0
    if args.augment:
        # Augmentation du TRAIN seulement, pour les données rares : chutes + nos propres vidéos
        src = np.array([source_of(v) for v in videos])
        sel = (split == "train") & ((y == classes.index("chute")) | (src == "moi"))
        Xa, ya = augment(X[sel], y[sel], np.random.default_rng(args.seed), copies=args.aug_copies)
        n_aug = len(Xa)
        X, y = np.concatenate([X, Xa]), np.concatenate([y, ya])
        videos = np.concatenate([videos, np.repeat(videos[sel], 1 + args.aug_copies)])
        split = np.concatenate([split, np.full(n_aug, "train", dtype=object)])
        print(f"Augmentation : +{n_aug} séquences d'entraînement (miroir, rotation, échelle, bruit)")
    X = X.reshape(len(X), -1).astype(np.float32)

    # Standardisation calculée sur le train uniquement (pas de fuite d'information)
    mu, sd = X[split == "train"].mean(0), X[split == "train"].std(0) + 1e-6
    X = (X - mu) / sd

    def loader(part, shuffle):
        m = split == part
        return DataLoader(TensorDataset(torch.from_numpy(X[m]), torch.from_numpy(y[m]).long()),
                          batch_size=args.batch, shuffle=shuffle)

    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    # Poids de classe inverses à la fréquence : compense le déséquilibre (chute rare)
    counts = np.bincount(y[split == "train"], minlength=len(classes))
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    model = MLP(X.shape[1], args.hidden, len(classes), args.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    split_table = pd.crosstab(pd.Series(np.array(classes)[y], name="classe"), pd.Series(split, name="ensemble"))
    split_videos = pd.crosstab(pd.Series(np.array(classes)[y], name="classe"),
                               pd.Series(split, name="ensemble"), values=videos, aggfunc=pd.Series.nunique)
    config = {**vars(args), "run_id": run_id, "n_params": int(n_params), "n_augmented": int(n_aug), "classes": classes,
              "class_weights": [round(float(w), 3) for w in class_w],
              "split_sequences": split_table.to_dict(), "split_videos": split_videos.fillna(0).astype(int).to_dict(),
              "architecture": str(model)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Run {run_id} — {n_params:,} paramètres")
    print(split_table, "\n")

    history, best, best_state, wait = [], np.inf, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1, *_ = run_epoch(model, train_dl, loss_fn, optimizer)
        va_loss, va_acc, va_f1, *_ = run_epoch(model, val_dl, loss_fn)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_acc": tr_acc, "val_acc": va_acc, "train_f1": tr_f1, "val_f1": va_f1})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = va_loss < best - 1e-4
        if improved:
            best, best_state, wait = va_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        print(f"époque {epoch:3d} | loss {tr_loss:.4f} / {va_loss:.4f} | acc {tr_acc:.3f} / {va_acc:.3f}"
              f" | F1 val {va_f1:.3f}{'  *' if improved else ''}", flush=True)
        build_report(run_dir, status=f"en cours — époque {epoch}/{args.epochs}")
        if wait >= args.patience:
            print(f"Early stopping : pas d'amélioration de la val loss depuis {args.patience} époques.")
            break

    # ---------------------------------------------------------- évaluation finale (meilleur modèle)
    model.load_state_dict(best_state)
    best_epoch = int(pd.DataFrame(history)["val_loss"].idxmin()) + 1
    te_loss, te_acc, te_f1, p, t = run_epoch(model, test_dl, loss_fn)
    cm = confusion_matrix(t, p, labels=range(len(classes)))
    rep = classification_report(t, p, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(run_dir / "confusion_matrix.csv")
    pd.DataFrame(rep).T.to_csv(run_dir / "classification_report.csv")
    print("\n" + classification_report(t, p, target_names=classes, zero_division=0))

    # Score par source : la vraie question est la généralisation à NOS vidéos (autre caméra, autre angle)
    src_test = np.array([source_of(v) for v in videos[split == "test"]])
    by_src = pd.DataFrame([{"source": s, "sequences": int((src_test == s).sum()),
                            "accuracy": round(accuracy_score(t[src_test == s], p[src_test == s]), 4),
                            "f1_macro": round(f1_score(t[src_test == s], p[src_test == s], average="macro"), 4),
                            "classes": ", ".join(sorted({classes[k] for k in t[src_test == s]}))}
                           for s in sorted(set(src_test))])
    by_src.to_csv(run_dir / "test_par_source.csv", index=False)
    print(by_src.to_string(index=False))

    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "config": config}, run_dir / "model.pt")
    metrics = {"run_id": run_id, "date": f"{datetime.now():%Y-%m-%d %H:%M}", "hidden": "-".join(map(str, args.hidden)),
               "dropout": args.dropout, "lr": args.lr, "batch": args.batch, "params": int(n_params),
               "epochs": len(history), "best_epoch": best_epoch, "train_time_s": round(time.time() - t0, 1),
               "val_loss": round(best, 4), "test_loss": round(te_loss, 4),
               "test_acc": round(te_acc, 4), "test_f1_macro": round(te_f1, 4)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    runs = EXP / "runs.csv"
    pd.concat([pd.read_csv(runs) if runs.exists() else pd.DataFrame(), pd.DataFrame([metrics])]).to_csv(runs, index=False)

    out = build_report(run_dir, status="terminé")
    print(f"Test : accuracy {te_acc:.3f}, F1 macro {te_f1:.3f}\nRapport : {out}")


if __name__ == "__main__":
    main()
