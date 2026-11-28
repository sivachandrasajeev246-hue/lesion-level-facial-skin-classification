"""Step 32: learning curve for the handcrafted features: macro-F1 vs fraction of training photos, with vs without
the GWO-PSO / core features. CV folds 1-4 of split v2, seed 42; test fold 0 is dropped right after loading.

  frozen:     the paper's frozen MobileNetV2 heads (s04 Full = embedding + GWO-PSO features, A1 = CNN-only), retrained
              here on a seeded fraction of each fold's training photos (whole photos), CPU, a few minutes
  fine-tuned: OOF predictions of the s12 configs lc_{10,25,50}_{hc,nohc} (100% = c2_caug / fx_nohc), as in s27;
              missing runs are skipped

  python s32_learning_curve.py -> outputs/results/learning_curve.csv, learning_curve.png
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU: never compete with a running GPU job ("" is not enough)

import json

import numpy as np
import pandas as pd
import torch

from common import OUT, apply_split
from s04_models import RES, metrics, train_predict
from s27_screen_sources import oof

torch.set_num_threads(4)
FRACS = (0.10, 0.25, 0.50, 1.00)
CV, SEED = (1, 2, 3, 4), 42
FT = {"hc": {0.10: "lc_10_hc", 0.25: "lc_25_hc", 0.50: "lc_50_hc", 1.00: "c2_caug"},
      "nohc": {0.10: "lc_10_nohc", 0.25: "lc_25_nohc", 0.50: "lc_50_nohc", 1.00: "fx_nohc"}}


def subsample(groups, tr, frac, seed):
    g = np.unique(groups[tr])
    keep = np.random.RandomState(seed).permutation(g)[:max(1, int(round(frac * len(g))))]
    return tr & np.isin(groups, keep)


def frozen(df, E, H):
    """OOF argmax for the frozen Full / CNN-only heads at each fraction. -> {(model, frac): preds}"""
    y, fold, groups = df["class"].values, df.fold.values, df.group.values
    out = {}
    for frac in FRACS:
        for label, kind in (("frozen Full (CNN + GWO-PSO)", "fusion"), ("frozen CNN-only (A1)", "cnn")):
            p = np.full(len(df), -1)
            for f in CV:
                tr = subsample(groups, fold != f, frac, SEED)
                te = fold == f
                X = E if kind == "cnn" else np.hstack([E, (H - H[tr].mean(0)) / (H[tr].std(0) + 1e-12)])
                p[te] = train_predict(kind, X[tr], y[tr], [X[te]], SEED)[0]
            out[(label, frac)] = p
            print(f"  {label} {frac:.0%}: mF1 {metrics(y, p)['macro_f1']:.4f}", flush=True)
    return out


def main():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    n_all = len(df)
    dev = df.fold.values != 0
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    E = np.load(OUT / "embeddings" / "mobilenetv2.npy", mmap_mode="r")[dev].astype(np.float32)
    H = df.loc[dev, sel].values.astype(np.float64)
    d = df[dev].reset_index(drop=True)
    y = d["class"].values
    P = frozen(d, E, H)
    for feats, names in FT.items():  # fine-tuned: OOF over the dev rows (eval_idx index the full features.csv)
        for frac, name in names.items():
            p = oof(name, n_all)
            if p is None:
                print(f"  {name}: runs missing, skipped", flush=True)
                continue
            P[(f"fine-tuned MobileNetV2 ({feats})", frac)] = p[dev]
    rows = []
    for (model, frac), p in P.items():
        m = metrics(y, p)
        rows.append({"model": model, "train_frac": frac, "acc": m["accuracy"], "mF1": m["macro_f1"],
                     "mF1_fold_mean": np.mean([metrics(y[d.fold == f], p[d.fold == f])["macro_f1"] for f in CV])})
    res = pd.DataFrame(rows).round(4)
    res.to_csv(RES / "learning_curve.csv", index=False)
    print(res.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, g in res.groupby("model", sort=False):
        ax.plot(g.train_frac * 100, g.mF1, "o-" if "Full" in model or "(hc)" in model else "o--", label=model)
    ax.set(xscale="log", xticks=[10, 25, 50, 100], xticklabels=["10", "25", "50", "100"],
           xlabel="training photos (%)", ylabel="OOF macro-F1 (CV folds 1-4, split v2)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "learning_curve.png", dpi=150)


if __name__ == "__main__":
    main()
