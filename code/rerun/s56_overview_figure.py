"""Step 56: framework overview figure (replaces the old Fig. 1 architecture diagram).

Short labels, simple white vector icons, and real thumbnails of one training-fold photograph (Facial Skin dataset,
MIT licence) for the input and ROI boxes. Details are in the caption and Section 3.
Output: Doc/paper/latex/figures/fig0_overview.png (300 dpi) and .pdf
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from common import CLASSES, OUT as ROUT, apply_split

ROOT = Path(__file__).resolve().parents[2]
OUTF = ROOT / "Doc" / "paper" / "latex" / "figures" / "fig0_overview"
PHOTO = "levle1_394_jpg.rf.ae2aa3600e54de0b4ec94ea0203875ba.jpg"   # training fold (never in the test fold)
CLS_RGB = {"acne": (0, 200, 0), "blackhead": (0, 255, 255), "darkspot": (255, 0, 0), "freckle": (255, 215, 0),
           "nodules": (30, 144, 255), "skinredness": (255, 0, 255)}

C = dict(orange="#F07F3C", lblue="#5B9BD5", green="#70AD47", yellow="#E0B000", teal="#3FA796",
         purple="#8E5EA2", blue="#2E75B6", red="#D9363E", dblue="#1F4E79", grey="#7F7F7F",
         ctx="#C55A11", line="#333333")
WH = "white"

fig, ax = plt.subplots(figsize=(10, 11.45))
ax.set_xlim(0, 100)
ax.set_ylim(5.5, 124)
ax.set_aspect("equal")
ax.axis("off")


# ------------------------------------------------------------------------------------------------ icons (white)
def ic_magnifier(x, y, s=1.0):
    ax.add_patch(Circle((x - 0.4 * s, y + 0.4 * s), 1.1 * s, fill=False, ec=C["line"], lw=2, zorder=6))
    ax.plot([x + 0.4 * s, x + 1.4 * s], [y - 0.4 * s, y - 1.4 * s], color=C["line"], lw=2.6, zorder=6)


def ic_crops(x, y, s=1.0):
    ax.add_patch(Rectangle((x - 1.5 * s, y - 1.5 * s), 3 * s, 3 * s, fill=False, ec=WH, lw=1.8, zorder=6))
    ax.add_patch(Rectangle((x - 0.6 * s, y - 0.6 * s), 1.2 * s, 1.2 * s, fc=WH, ec=WH, lw=1.2, zorder=6))


def ic_hist(x, y, s=1.0):
    for i, h in enumerate((1.2, 2.4, 1.7, 2.9)):
        ax.add_patch(Rectangle((x - 1.6 * s + i * 0.85 * s, y - 1.4 * s), 0.6 * s, h * s, fc=WH, ec="none", zorder=6))


def ic_funnel(x, y, s=1.0, col=WH):
    ax.add_patch(Polygon([(x - 1.6 * s, y + 1.4 * s), (x + 1.6 * s, y + 1.4 * s), (x + 0.35 * s, y - 0.1 * s),
                          (x + 0.35 * s, y - 1.5 * s), (x - 0.35 * s, y - 1.1 * s), (x - 0.35 * s, y - 0.1 * s)],
                         fc=col, ec="none", zorder=6))


def ic_check(x, y, s=1.0):
    for i in range(3):
        yy = y + 1.1 * s - i * 1.1 * s
        ax.plot([x - 1.6 * s, x - 1.2 * s, x - 0.7 * s], [yy, yy - 0.35 * s, yy + 0.35 * s], color=WH, lw=1.6,
                zorder=6)
        ax.plot([x - 0.2 * s, x + 1.6 * s], [yy, yy], color=WH, lw=1.6, zorder=6)


def ic_blob(x, y, s=1.0):
    ax.add_patch(Ellipse((x, y), 3.0 * s, 2.2 * s, angle=20, fc="none", ec=WH, lw=1.8, ls="--", zorder=6))
    ax.add_patch(Ellipse((x, y), 1.7 * s, 1.2 * s, angle=20, fc=WH, ec="none", zorder=6))


def ic_layers(x, y, s=1.0):
    for i in range(3):
        xx = x - 1.3 * s + i * 1.0 * s
        ax.add_patch(Rectangle((xx, y - 1.4 * s + i * 0.25 * s), 0.6 * s, 2.8 * s - i * 0.5 * s, fc=WH, ec="none",
                               zorder=6))
    ax.text(x + 1.9 * s, y + 1.3 * s, "❄", fontsize=9, color=WH, ha="center", va="center", zorder=7)


def ic_ruler(x, y, s=1.0):
    ax.add_patch(Rectangle((x - 1.7 * s, y - 0.7 * s), 3.4 * s, 1.4 * s, fc="none", ec=WH, lw=1.6, zorder=6))
    for i in range(1, 6):
        xx = x - 1.7 * s + i * 0.57 * s
        ax.plot([xx, xx], [y + 0.7 * s, y + (0.7 - (0.7 if i % 2 else 0.45)) * s], color=WH, lw=1.2, zorder=6)


def ic_vector(x, y, s=1.0):
    for i in range(4):
        ax.add_patch(Rectangle((x - 1.7 * s + i * 0.9 * s, y - 0.4 * s), 0.7 * s, 0.8 * s, fc=WH, ec="none",
                               zorder=6))


def ic_token(x, y, s=1.0):
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    ax.add_patch(Polygon(np.c_[x + 1.5 * s * np.cos(ang), y + 1.5 * s * np.sin(ang)], fc="none", ec=WH, lw=1.8,
                         zorder=6))
    ax.add_patch(Circle((x, y), 0.55 * s, fc=WH, ec="none", zorder=6))


def ic_bars(x, y, s=1.0):
    for i, h in enumerate((0.6, 2.8, 0.9, 0.5)):
        ax.add_patch(Rectangle((x - 1.6 * s + i * 0.85 * s, y - 1.4 * s), 0.6 * s, h * s, fc=WH, ec="none", zorder=6))


def ic_split(x, y, s=1.0):
    ax.add_patch(Rectangle((x - 1.7 * s, y - 1.2 * s), 2.1 * s, 2.4 * s, fc=WH, ec="none", zorder=6))
    ax.add_patch(Rectangle((x + 0.6 * s, y - 1.2 * s), 1.1 * s, 2.4 * s, fc="none", ec=WH, lw=1.5, zorder=6))


def ic_heat(x, y, s=1.0):
    for r, c in ((1.6, "#FFE699"), (1.1, "#F4B183"), (0.55, "#E0301E")):
        ax.add_patch(Circle((x, y), r * s, fc=c, ec="none", zorder=6))


def ic_cards(x, y, s=1.0):
    for i in range(3):
        ax.add_patch(Rectangle((x - 1.5 * s + i * 0.5 * s, y - 1.2 * s + i * 0.45 * s), 2.0 * s, 1.6 * s, fc=WH,
                               ec=C["grey"], lw=0.8, zorder=6 + i))


SHOW_ICONS = False   # plain boxes, no icons

# ------------------------------------------------------------------------------------------------ drawing helpers
def box(cx, cy, w, h, title, sub="", fc="#fff", tc="white", icon=None, lw=1.2, ls="-", ec="#333333", tsize=12,
        ssize=9.5, z=2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    tx = cx
    if icon and SHOW_ICONS:
        icon(cx - w / 2 + 3.2, cy)
        tx = cx + 2.0
    if sub:
        ax.text(tx, cy + 0.85, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, zorder=z + 1)
        ax.text(tx, cy - 1.25, sub, ha="center", va="center", fontsize=ssize, color=tc, zorder=z + 1)
    else:
        ax.text(tx, cy, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc, zorder=z + 1)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=C["line"],
                                 ls=ls, zorder=1, shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color=C["line"], lw=1.4, zorder=1, solid_capstyle="round")


def thumb(img, x0, y0, size):
    ax.imshow(img, extent=(x0, x0 + size, y0, y0 + size), zorder=3)
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, ec="#333333", lw=1.2, zorder=4))


# ------------------------------------------------------------------------------------------------ thumbnails
df = apply_split(pd.read_csv(ROUT / "features.csv", usecols=["image_path", "group", "x1", "y1", "x2", "y2",
                                                                 "class", "fold"]), "v2")
rows = df[df.image_path.str.endswith(PHOTO)]
assert len(rows) and (rows.fold != 0).all(), "thumbnail photo must come from a training fold"
img = cv2.cvtColor(cv2.imread(rows.image_path.iloc[0]), cv2.COLOR_BGR2RGB)
boxed = img.copy()
for r in rows.itertuples():
    lab = r._7 if isinstance(r._7, str) else CLASSES[int(r._7)]
    cv2.rectangle(boxed, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), CLS_RGB[lab], 3)
cx_, cy_ = int((rows.x1.min() + rows.x2.max()) / 2), int((rows.y1.min() + rows.y2.max()) / 2)
half = int(max(rows.x2.max() - rows.x1.min(), rows.y2.max() - rows.y1.min()) / 2 + 25)
x0_, y0_ = max(cx_ - half, 0), max(cy_ - half, 0)
boxed = boxed[y0_:y0_ + 2 * half, x0_:x0_ + 2 * half]
pts = [(int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2)) for r in rows.itertuples()]

# ------------------------------------------------------------------------------------------------ layout
W, BW = 40, 29
XL, XM, XR = 17, 50, 83

# input + ROI (generic icons; no real face image)
def ic_photo(x, y, s=1.0):
    ax.add_patch(Rectangle((x - 1.7 * s, y - 1.3 * s), 3.4 * s, 2.6 * s, fill=False, ec=WH, lw=1.8, zorder=6))
    ax.add_patch(Polygon([(x - 1.4 * s, y - 1.0 * s), (x - 0.3 * s, y + 0.4 * s), (x + 0.4 * s, y - 0.3 * s),
                          (x + 0.8 * s, y + 0.1 * s), (x + 1.4 * s, y - 1.0 * s)], fc=WH, ec="none", zorder=6))
    ax.add_patch(Circle((x + 0.9 * s, y + 0.7 * s), 0.3 * s, fc=WH, ec="none", zorder=6))


def ic_roi(x, y, s=1.0):
    for dx, dy, w in ((-1.6, 0.1, 1.5), (0.3, -1.4, 1.3), (0.5, 0.4, 1.0)):
        ax.add_patch(Rectangle((x + dx * s, y + dy * s), w * s, w * s, fill=False, ec=WH, lw=1.5, zorder=6))
        ax.add_patch(Circle((x + (dx + w / 2) * s, y + (dy + w / 2) * s), 0.22 * s, fc=WH, ec="none", zorder=6))


box(50, 117, W, 6, "Facial Skin Photograph", fc=C["orange"], icon=ic_photo, tsize=11.5)
arrow(50, 113.8, 50, 110.6)
box(50, 107, W, 6, "Lesion ROIs", fc=C["lblue"], icon=ic_roi)
box(84, 107, 19, 6, "Detector", fc="white", tc="#1a1a1a", icon=ic_magnifier, ls="--", tsize=11)
arrow(74.3, 107, 70.4, 107, ls="--")
# photograph -> detector (dashed), so the detector has an input
ax.plot([70.4, 84], [117, 117], color=C["line"], lw=1.4, ls="--", zorder=1)
arrow(84, 117, 84, 110.6, ls="--")
arrow(50, 103.8, 50, 101.6)
box(50, 98, W, 6, "Tight + Wide Crops", fc=C["lblue"], icon=ic_crops)

# three branches
line([50, 50], [94.8, 92.5])
line([XL, XR], [92.5, 92.5])
for x in (XL, XM, XR):
    arrow(x, 92.5, x, 90.4)
box(XL, 87, BW, 6, "Handcrafted", "color · texture", fc=C["green"], icon=ic_hist)
box(XM, 87, BW, 6, "SAM Mask", fc=C["teal"], icon=ic_blob)
box(XR, 87, BW, 6, "Frozen Backbone", "DINOv2 / ConvNeXt", fc=C["purple"], icon=ic_layers, tsize=11)
for x in (XL, XM, XR):
    arrow(x, 83.8, x, 80.6)
box(XL, 77, BW, 6, "GWO–PSO", "feature selection", fc=C["yellow"], icon=ic_funnel)
box(XM, 77, BW, 6, "Mask Descriptors", "size · shape · contrast", fc=C["teal"], icon=ic_ruler, tsize=11)
box(XR, 77, BW, 6, "Embeddings", fc=C["blue"], icon=ic_vector)
arrow(XL, 73.8, XL, 70.6)
box(XL, 67, BW, 6, "7 Selected Features", fc=C["green"], icon=ic_check, tsize=10.5)

# merge into token
# each branch gets its own arrowhead into the token box
line([XL, XL], [63.8, 61.8])
line([XL, 38], [61.8, 61.8])
arrow(38, 61.8, 38, 59.4)
arrow(XM, 73.8, XM, 59.4)
line([XR, XR], [73.8, 61.8])
line([XR, 62], [61.8, 61.8])
arrow(62, 61.8, 62, 59.4)
box(50, 56, W, 6, "Lesion Token", fc=C["orange"], icon=ic_token)

# context transformer
arrow(50, 52.8, 50, 49.4)
box(50, 42.5, 60, 12, "", fc=C["ctx"], lw=2.8, ec="#7a2e00")
ax.text(39, 45.2, "PHOTO-CONTEXT", ha="center", va="center", fontsize=14, fontweight="bold", color="white", zorder=4)
ax.text(39, 41.6, "SET TRANSFORMER", ha="center", va="center", fontsize=14, fontweight="bold", color="white",
        zorder=4)
ax.text(39, 38.2, "lesions attend to each other", ha="center", va="center", fontsize=9.5, color="white",
        style="italic", zorder=4)
g = [(63.5, 46.2), (70.5, 47.2), (76.5, 43), (71.5, 38.3), (64.5, 39.2)]
for i, p in enumerate(g):
    for q in g[i + 1:]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color="white", lw=0.9, alpha=0.75, zorder=4)
for p, col in zip(g, ("acne", "blackhead", "darkspot", "nodules", "freckle")):
    ax.add_patch(Circle(p, 1.5, fc="white", ec="white", lw=1.4, zorder=5))

# head, ensemble, evaluation, explainability
arrow(50, 36.2, 50, 33.4)
box(50, 30, W, 6, "Lesion Class (6)", fc=C["red"], icon=ic_bars)
arrow(50, 26.8, 50, 23.6)
for k, off in enumerate((1.5, 0.75)):
    ax.add_patch(FancyBboxPatch((50 - W / 2 + off, 17 - off), W, 6, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc="#D9D9D9", ec="#555555", lw=1.0, zorder=1.5 + k * 0.1))
box(50, 20, W, 6, "Ensemble", "3 models × 5 seeds", fc="#8C8C8C", icon=ic_cards, z=3)
arrow(50, 16.0, 50, 13.6)
box(50, 10, W, 6, "Photo-grouped Evaluation", fc=C["dblue"], icon=ic_split, tsize=11.5)
arrow(70.4, 10, 73.4, 10)
box(85, 10, 22, 6, "Explainability", fc=C["dblue"], icon=ic_heat, tsize=10)

fig.savefig(OUTF.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUTF.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
print("wrote", OUTF.with_suffix(".png"))
