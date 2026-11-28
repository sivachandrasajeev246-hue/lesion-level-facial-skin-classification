"""Step 57: methodology flowchart of the corrected study, one box per step of the rerun code (no icons).

Boxes follow the scripts: s01 ROI extraction / handcrafted features, s18-s19 duplicate audit and photograph-grouped
split v2, s02/s09/s10 embeddings and SAM descriptors, s03 GWO-PSO (training folds only), s05/s12/s34 baselines,
s13 photo-context set transformer, s15/s40 ensemble selection on CV, s22 pre-registered single test evaluation,
s48 rotation, s23-s24 external cohort, s37 post-hoc tests, s50 explainability, s49 detector.
Output: Doc/paper/latex/figures/fig_method_flow.png (300 dpi) and .pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUTF = ROOT / "Doc" / "paper" / "latex" / "figures" / "fig_method_flow"

C = dict(orange="#F07F3C", lblue="#5B9BD5", green="#70AD47", yellow="#E0B000", teal="#3FA796",
         purple="#8E5EA2", blue="#2E75B6", red="#D9363E", dblue="#1F4E79", grey="#8C8C8C",
         ctx="#C55A11", line="#333333")
BAND = dict(data="#EEF3F9", feat="#EFF6EA", dev="#FDF1E8", test="#FBE9EA", more="#EEF0F4")

fig, ax = plt.subplots(figsize=(10, 13.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 132)
ax.set_aspect("equal")
ax.axis("off")


SHOW_SUB = False   # titles only; details are in the Methods text and caption


def box(cx, cy, w, h, title, sub="", fc="#fff", tc="white", lw=1.2, ls="-", ec="#333333", tsize=12.5, ssize=10.5,
        z=2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if sub and SHOW_SUB:
        ax.text(cx, cy + 1.0, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc,
                zorder=z + 1)
        ax.text(cx, cy - 1.45, sub, ha="center", va="center", fontsize=ssize, color=tc, zorder=z + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize + 1, fontweight="bold", color=tc, zorder=z + 1)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=C["line"],
                                 ls=ls, zorder=1, shrinkA=0, shrinkB=0))


def line(xs, ys, ls="-"):
    ax.plot(xs, ys, color=C["line"], lw=1.4, ls=ls, zorder=1, solid_capstyle="round")


def band(y0, y1, key, label):
    ax.add_patch(FancyBboxPatch((1, y0), 98, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5", fc=BAND[key],
                                ec="#B0B7C3", lw=0.8, zorder=0))
    ax.text(2.6, y1 - 1.6, label, ha="left", va="center", fontsize=11, fontweight="bold", color="#3A3F4A",
            zorder=1)


W, H = 44, 6.2
X = 50
XL, XM, XR = 19, 50, 81
BW = 27

# ---------------------------------------------------------------- 1 data
band(105, 131, "data", "1  Data and split")
box(X, 125, W, H, "Facial Skin Photographs", "597 photos × 3 augmented copies", fc=C["orange"])
arrow(X, 121.6, X, 119.4)
box(X, 116, W, H, "Lesion ROI Extraction", "expert boxes · 6 classes", fc=C["lblue"])
arrow(X, 112.6, X, 110.9)
box(X, 108, W, 5.6, "Photo-grouped Split", "after duplicate audit", fc=C["dblue"])

# ---------------------------------------------------------------- 2 features
band(72.5, 103, "feat", "2  Lesion features")
line([X, X], [105.2, 99.6])
line([XL, XR], [99.6, 99.6])
for x in (XL, XM, XR):
    arrow(x, 99.6, x, 97.6)
box(XL, 94.2, BW, H, "Handcrafted", "RGB · CIELAB · GLCM (33)", fc=C["green"], ssize=10)
box(XM, 94.2, BW, H, "SAM Lesion Mask", "box-prompted", fc=C["teal"])
box(XR, 94.2, BW, H, "Frozen Backbones", "DINOv2-S · ConvNeXt-T", fc=C["purple"], ssize=10)
for x in (XL, XM, XR):
    arrow(x, 90.8, x, 88.4)
box(XL, 85, BW, H, "GWO–PSO Selection", "training folds only", fc=C["yellow"], tsize=11)
box(XM, 85, BW, H, "Mask Descriptors", "size · shape · contrast", fc=C["teal"])
box(XR, 85, BW, H, "Embeddings", "tight + wide crops", fc=C["blue"])
arrow(XL, 81.6, XL, 80.0)
box(XL, 77, BW, 5.2, "7 Selected Features", fc=C["green"], tsize=11)
# merge
line([XL, XL], [74.1, 73.6])
line([XL, 40], [73.6, 73.6])
line([XM, XM], [81.6, 73.6])
line([XR, XR], [81.6, 73.6])
line([XR, 60], [73.6, 73.6])

# ---------------------------------------------------------------- 3 development
band(39.5, 70.5, "dev", "3  Model development")
arrow(40, 73.6, 40, 66.6)
arrow(XM, 73.6, XM, 66.6)
arrow(60, 73.6, 60, 66.6)
box(X, 63, W, H, "Lesion Token", "embeddings + 28 descriptors", fc=C["orange"])
arrow(X, 59.6, X, 57.4)
box(X, 53.6, 60, 6.6, "Photo-Context Set Transformer", "all lesions of a photo attend to each other",
    fc=C["ctx"], lw=2.4, ec="#7a2e00", tsize=13.5)
arrow(X, 50.1, X, 48.0)
box(X, 44.6, W, H, "Ensemble Selection on CV", "3 models × 5 seeds", fc=C["grey"])

# ---------------------------------------------------------------- 4 test
band(25.5, 37.5, "test", "4  Final evaluation")
arrow(X, 41.2, X, 34.4)
box(X, 31, W, H, "Test Set Evaluation", "single test evaluation", fc=C["red"])
# ---------------------------------------------------------------- 5 further analyses
band(1, 23.5, "more", "5  Further analyses")
line([X, X], [27.6, 18.2])
xs = (13.5, 37.8, 62.2, 86.5)
line([xs[0], xs[-1]], [18.2, 18.2])
for x in xs:
    arrow(x, 18.2, x, 16.4)
bw = 22.5
box(xs[0], 12.6, bw, 6.6, "5-fold Rotation", "all photos tested", fc=C["dblue"], tsize=11.5, ssize=10)
box(xs[1], 12.6, bw, 6.6, "External Cohort", "label agreement", fc=C["dblue"], tsize=11.5, ssize=10)
box(xs[2], 12.6, bw, 6.6, "Error Analysis", "class · size · tone", fc=C["dblue"], tsize=11.5, ssize=10)
box(xs[3], 12.6, bw, 6.6, "Explainability", "Grad-CAM · occlusion", fc=C["dblue"], tsize=11.5, ssize=10)
box(X, 4.6, 46, 5.0, "End-to-end: Detector + Classifier", fc="white", tc="#1a1a1a", ls="--", tsize=11.5)

fig.savefig(OUTF.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUTF.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
print("wrote", OUTF.with_suffix(".png"))
