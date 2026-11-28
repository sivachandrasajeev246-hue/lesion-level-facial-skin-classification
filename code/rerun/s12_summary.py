"""Summarise CV screening runs from Checkpoints/: pooled out-of-fold metrics over folds 1-4 per experiment,
plus post-hoc per-class logit-bias tuning for macro-F1 (plan 2.9), fitted nested (on 3 folds' OOF, applied
to the 4th) so the tuned score is not optimistic.

  python s12_summary.py [phase ...]      (default: p2 p2ctx)  -> outputs/results/screen_phase2.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ckpt import CKPT
from common import NUM_CLASSES, OUT
from s04_models import RES, metrics


def tune_bias(logp, y, iters=3, grid=np.linspace(-2, 2, 41)):
    b = np.zeros(NUM_CLASSES)
    for _ in range(iters):
        for c in range(NUM_CLASSES):
            best = max(grid, key=lambda v: f1_score(y, (logp + np.r_[b[:c], v, b[c + 1:]]).argmax(1),
                                                    average="macro"))
            b[c] = best
    return b


def collect(exp_dir, y):
    parts = []
    for k in (1, 2, 3, 4):
        f = exp_dir / f"cv_{k}" / "seed_42" / "preds_eval.npz"
        if not f.exists():
            return None
        z = np.load(f)
        parts.append((k, z["eval_idx"], z["eval_probs"]))
    return parts


def main():
    phases = sys.argv[1:] or ["p2", "p2ctx"]
    y = pd.read_csv(OUT / "features.csv")["class"].values
    rows = []
    for ph in phases:
        for exp_dir in sorted((CKPT / ph).glob("*__*")):
            parts = collect(exp_dir, y)
            if parts is None:
                continue
            idx = np.concatenate([p[1] for p in parts])
            probs = np.concatenate([p[2] for p in parts])
            m = metrics(y[idx], probs.argmax(1))
            tuned = np.zeros(len(idx), int)
            fold_of = np.concatenate([[k] * len(p[1]) for k, p in zip((1, 2, 3, 4), parts)])
            logp = np.log(probs + 1e-9)
            for k in (1, 2, 3, 4):
                fit, app = fold_of != k, fold_of == k
                tuned[app] = (logp[app] + tune_bias(logp[fit], y[idx][fit])).argmax(1)
            mt = metrics(y[idx], tuned)
            ep = [int(pd.read_csv(exp_dir / f"cv_{k}" / "seed_42" / "metrics.csv")["val_mF1"].idxmax()) + 1
                  for k in (1, 2, 3, 4)]
            rows.append({"phase": ph, "experiment": exp_dir.name, "oof_acc": round(m["accuracy"], 4),
                         "oof_mF1": round(m["macro_f1"], 4), "oof_wF1": round(m["weighted_f1"], 4),
                         "oof_mF1_biastuned": round(mt["macro_f1"], 4), "oof_acc_biastuned": round(mt["accuracy"], 4),
                         **{k: round(v, 3) for k, v in m.items() if k.startswith("f1_")},
                         "best_epochs": "/".join(map(str, ep))})
    df = pd.DataFrame(rows).sort_values("oof_mF1", ascending=False)
    df.to_csv(RES / "screen_phase2.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
