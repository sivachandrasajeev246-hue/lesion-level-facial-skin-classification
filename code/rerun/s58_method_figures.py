"""Step 58: the three data/feature figures of Section 3 (Proposed Method), regenerated for the corrected study.

  fig_roi_sizes            : lesion size per class (log10 of ROI box area, px^2), all 15,129 lesions (data description)
  fig_feature_corr         : hierarchically clustered Pearson correlation of the 33 handcrafted features,
                             computed on the training folds of split v2 only (test fold 0 excluded)
  fig_gwo_pso_convergence  : best-so-far fitness of the hybrid GWO-PSO run used in the paper
                             (outputs/feature_selection/hybrid_bal_wf1.json; v1 training data, which contains no
                             v2 test photograph), 15 GWO + 15 PSO iterations; values match Table 'tab:stages'

Output: Doc/paper/latex/figures/<name>.png (300 dpi) and .pdf
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from common import CLASSES, OUT, ROOT, apply_split, load_features

FIG = ROOT / "Doc" / "paper" / "latex" / "figures"
NAMES = {"acne": "Acne", "blackhead": "Blackhead", "darkspot": "Darkspot", "freckle": "Freckle",
         "nodules": "Nodules", "skinredness": "Skin redness"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def label(c):
    return NAMES[c if isinstance(c, str) else CLASSES[int(c)]]


# ------------------------------------------------------------------------------------------- ROI sizes
def roi_sizes(df):
    df = df.assign(name=df["class"].map(label), la=np.log10(df.roi_w * df.roi_h))
    order = [NAMES[c] for c in CLASSES]
    data = [df.loc[df.name == n, "la"].values for n in order]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    parts = ax.violinplot(data, positions=range(len(order)), widths=0.8, showmedians=True, showextrema=False)
    for b in parts["bodies"]:
        b.set_facecolor("#5B9BD5")
        b.set_edgecolor("#2E5F8E")
        b.set_alpha(0.85)
    parts["cmedians"].set_color(INK)
    for i, d in enumerate(data):
        ax.text(i, d.max() + 0.12, f"n={len(d):,}", ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel(r"log$_{10}$ ROI area (px$^2$)")
    ax.set_ylim(min(d.min() for d in data) - 0.2, max(d.max() for d in data) + 0.6)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_roi_sizes")


# ------------------------------------------------------------------------------------------- correlation
def feature_corr(df, feat):
    tr = apply_split(df, "v2")
    tr = tr[tr.fold != 0]
    c = tr[feat].corr().values
    d = squareform(1 - np.abs(c), checks=False)
    o = leaves_list(linkage(d, "average"))
    names = [feat[i].replace("glcm_", "GLCM ").replace("_", " ") for i in o]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(c[np.ix_(o, o)], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(o)), names, rotation=90, fontsize=8.5)
    ax.set_yticks(range(len(o)), names, fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Pearson correlation")
    save(fig, "fig_feature_corr")
    return len(tr)


# ------------------------------------------------------------------------------------------- GWO-PSO
def convergence():
    h = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["history"]
    best = [x["best_so_far"] for x in h]
    it = [x["iter_best"] for x in h]
    n_gwo = sum(x["stage"] == "gwo" for x in h)
    x = np.arange(len(h))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(0.5, n_gwo + 0.5, color="#FDF1E8", zorder=0)
    ax.axvspan(n_gwo + 0.5, len(h) - 0.5, color="#EEF3F9", zorder=0)
    ax.plot(x, it, "o", ms=4, color="#9a9a9a", label="best fitness in iteration", zorder=2)
    ax.step(x, best, where="post", color="#C55A11", lw=2.2, label="best fitness so far", zorder=3)
    top = max(best)
    ax.text(n_gwo / 2 + 0.5, top + 0.004, "GWO (exploration)", ha="center", fontsize=10, color=INK)
    ax.text(n_gwo + (len(h) - n_gwo) / 2, top + 0.004, "PSO (refinement)", ha="center", fontsize=10, color=INK)
    ax.set_xlabel("Iteration (0 = initial population)")
    ax.set_ylabel("Fitness (weighted F1 − size penalty)")
    ax.set_xlim(-0.5, len(h) - 0.5)
    ax.set_ylim(min(it) - 0.01, top + 0.012)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_gwo_pso_convergence")
    return best[0], best[n_gwo], best[-1]


if __name__ == "__main__":
    df, feat = load_features()
    roi_sizes(df)
    n = feature_corr(df, feat)
    print("correlation on", n, "training-fold lesions,", len(feat), "features")
    print("convergence init / GWO / PSO:", convergence())
