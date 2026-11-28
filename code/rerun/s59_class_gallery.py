"""Step 59: per-class lesion gallery, easy -> hard classes (test fold 0, stored s22 context-ensemble predictions;
no new test run).

Rule fixed before drawing: rows = classes ordered by the context ensemble's test F1 (highest first). In each row,
N_OK lesions the ensemble labels correctly and N_BAD it labels wrongly, drawn uniformly at random (numpy seed 0)
from that class's test lesions; a wrong crop is captioned with the predicted class. Crops show only the lesion and
a small skin margin (box enlarged 2x, at least 40 px); for large region boxes (> 90 px, freckle / redness areas)
a central patch inside the box (0.3 x its shorter side, at most 140 px) is shown instead. No face is identifiable.
-> Doc/paper/figures/fig15_class_gallery.{png,pdf}
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from common import CLASSES, OUT, ROOT, apply_split
from s53_qualitative_figure import MEMBERS, ensemble, rgb

FIG = ROOT / "Doc" / "paper" / "figures"
NAMES = {"acne": "Acne", "blackhead": "Blackhead", "darkspot": "Darkspot", "freckle": "Freckle",
         "nodules": "Nodules", "skinredness": "Skin redness"}
N_OK, N_BAD, SIDE, BIG = 5, 3, 112, 90
_cache = {}


def crop(r):
    if r.image_path not in _cache:
        _cache[r.image_path] = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
    img = _cache[r.image_path]
    H, W = img.shape[:2]
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    bw, bh = r.x2 - r.x1, r.y2 - r.y1
    big = max(bw, bh) > BIG
    # small lesion: box + skin margin; large region box (freckle / redness areas cover much of the face):
    # a central patch inside the box only, so no eyes or full face are shown
    s = min(0.3 * min(bw, bh), 140) if big else max(max(bw, bh, 20) * 2.0, 40)
    x0, y0 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    x1, y1 = int(min(cx + s / 2, W)), int(min(cy + s / 2, H))
    c = img[y0:y1, x0:x1]
    k = SIDE / max(c.shape[:2])
    c = cv2.resize(c, (max(int(c.shape[1] * k), 1), max(int(c.shape[0] * k), 1)), interpolation=cv2.INTER_CUBIC)
    box = None if big else ((r.x1 - x0) * k, (r.y1 - y0) * k, bw * k, bh * k)
    return c, box


def main():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    te = df[df.fold == 0].copy()
    te["y"] = te["class"].map(CLASSES.index) if te["class"].dtype == object else te["class"]
    te["p"] = ensemble(MEMBERS["context"], te.index.values)
    f1 = f1_score(te.y, te.p, average=None, labels=range(6))
    rec = recall_score(te.y, te.p, average=None, labels=range(6))
    order = np.argsort(-f1)
    print({CLASSES[i]: round(f1[i], 3) for i in order})

    rng = np.random.default_rng(0)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    ncol = N_OK + N_BAD
    fig, ax = plt.subplots(6, ncol, figsize=(7.4, 6.4), gridspec_kw={"wspace": 0.06, "hspace": 0.28})
    for row, ci in enumerate(order):
        sub = te[te.y == ci]
        ok, bad = sub[sub.p == ci], sub[sub.p != ci]
        pick = [(r, True) for r in ok.iloc[rng.permutation(len(ok))[:N_OK]].itertuples()]
        pick += [(r, False) for r in bad.iloc[rng.permutation(len(bad))[:N_BAD]].itertuples()]
        if len(bad) < N_BAD:
            ax[row, N_OK + 1].text(0.5, 0.5, f"{len(bad)} of {len(sub)}\nmisclassified", ha="center",
                                   va="center", fontsize=7.5, color="#c62828", transform=ax[row, N_OK + 1].transAxes)
        for j in range(ncol):
            a = ax[row, j]
            a.set_xticks([]), a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if j >= len(pick):
                continue
            r, good = pick[j]
            c, box = crop(r)
            a.imshow(c)
            if box:
                a.add_patch(plt.Rectangle(box[:2], *box[2:], fill=False, ec=rgb(CLASSES[ci]), lw=1.0))
            for s in a.spines.values():
                s.set_visible(True)
                s.set_edgecolor("#2e7d32" if good else "#c62828")
                s.set_linewidth(2.0)
            if not good:
                a.set_xlabel(f"→ {NAMES[CLASSES[r.p]]}", fontsize=6.5, color="#c62828", labelpad=1)
        ax[row, 0].set_ylabel(f"{NAMES[CLASSES[ci]]}\nF1 {f1[ci]:.2f}\nrecall {rec[ci]:.2f}\nn={len(sub)}",
                              rotation=0, ha="right", va="center", fontsize=7.5, labelpad=6)
    ax[0, N_OK // 2].set_title("correctly classified (green frame)", fontsize=8, color="#2e7d32")
    ax[0, N_OK + N_BAD // 2].set_title("misclassified (red frame)", fontsize=8, color="#c62828")
    fig.text(0.015, 0.5, "classes ordered by test F1", rotation=90, va="center", ha="center", fontsize=7.5,
             color="#555555")
    fig.text(0.015, 0.88, "easier ↑", ha="center", fontsize=7.5, color="#555555")
    fig.text(0.015, 0.11, "harder ↓", ha="center", fontsize=7.5, color="#555555")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig15_class_gallery.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig15_class_gallery.pdf", bbox_inches="tight")
    print("saved fig15_class_gallery")


if __name__ == "__main__":
    main()
