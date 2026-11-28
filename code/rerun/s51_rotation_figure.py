"""Step 51: figure for the s48 5-fold rotation (reads saved results only). -> Doc/paper/figures/fig13_rotation.{png,pdf}"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, ROOT

RES = OUT / "results"
FIG = ROOT / "Doc" / "paper" / "figures"
MODELS = [("Improved MobileNetV2 (main)", "Improved MobileNetV2", "#7f7f7f", "o"),
          ("Ablation: without handcrafted features", "MobileNetV2, no features", "#e8743b", "s"),
          ("Crop-only ensemble", "Crop-only ensemble", "#404040", "D"),
          ("Context ensemble (nested selection)", "Context ensemble", "#1baa7d", "D")]

turn = pd.read_csv(RES / "rotation_per_turn.csv")
pooled = pd.read_csv(RES / "rotation_models.csv").set_index("model")
sc = json.load(open(RES / "rotation_scores.json"))

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [2.2, 2.2, 1.6]})
for p, metric, lab in ((0, "accuracy", "Accuracy"), (1, "macro_f1", "Macro-F1")):
    for k, (m, name, col, mk) in enumerate(MODELS):
        t = turn[turn.model == m].sort_values("turn")
        x = t.turn.values + (k - 1.5) * 0.12
        ax[p].plot(x, t[metric], mk, color=col, ms=5, label=name if p == 0 else None)
        ax[p].hlines(pooled.loc[m, metric], -0.4, 4.4, colors=col, linestyles=":", lw=1)
    ax[p].set_xticks(range(5), [f"T{t}" for t in range(5)])
    ax[p].set_xlabel("test fold (turn)")
    ax[p].set_title(f"({'ab'[p]}) {lab} per test fold\n(dotted = pooled over all 597 photos)", fontsize=8)
    ax[p].grid(axis="y", lw=0.3)
comp = sc["comparisons (delta = first - second)"]
rows = [("Context vs\nimproved MobileNetV2", comp["Context ensemble (nested selection) vs Improved MobileNetV2 (main)"]),
        ("Context vs\ncrop-only", comp["Context ensemble (nested selection) vs Crop-only ensemble"]),
        ("MobileNetV2 with vs\nwithout features",
         comp["Improved MobileNetV2 (main) vs Ablation: without handcrafted features"])]
for i, (name, c) in enumerate(rows):
    ax[2].errorbar(c["delta_macro_f1"], i, xerr=[[c["delta_macro_f1"] - c["ci95_low"]], [c["ci95_high"] - c["delta_macro_f1"]]],
                   fmt="D" if i < 2 else "o", color="#1baa7d" if i < 2 else "#2f6fd6", capsize=3, ms=5)
ax[2].axvline(0, color="black", lw=0.8)
ax[2].set_yticks(range(3), [r[0] for r in rows], fontsize=7.5)
ax[2].invert_yaxis()
ax[2].set_xlabel("Δ macro-F1 [95% CI]")
ax[2].set_title("(c) Pre-specified\ncomparisons (pooled)", fontsize=8)
fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "fig13_rotation.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig13_rotation.pdf", bbox_inches="tight")
print("saved fig13_rotation")
