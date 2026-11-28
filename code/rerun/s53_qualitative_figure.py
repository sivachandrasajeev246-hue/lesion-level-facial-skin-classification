"""Step 53: qualitative figure of the classifier on expert boxes (test fold 0, stored s22 predictions; no new test run).

Rule fixed before drawing (written here, not chosen by looking): among test photos with >= 3 lesions, one photo per
source group, rank by the number of lesions that the context ensemble classifies correctly while the crop-only ensemble
does not ("fixed"); show the top 2. Then show the photo with the most lesions that crop-only gets right and context gets
wrong ("broken"), so the figure also shows where context hurts. Ties: more lesions, then file name.
Columns: expert labels | crop-only ensemble | context ensemble. Solid box = correct, dashed box with a red cross = wrong.
-> Doc/paper/figures/fig14_qualitative.{png,pdf}
"""
import glob

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES, OUT, ROOT, SEEDS, apply_split

FIG = ROOT / "Doc" / "paper" / "figures"
COL = {"acne": (0, 200, 0), "blackhead": (0, 220, 220), "darkspot": (255, 0, 0), "freckle": (255, 215, 0),
       "nodules": (30, 144, 255), "skinredness": (255, 0, 255)}
MEMBERS = {"context": ["v2_ctx_set_s_sog", "v2_ctx_set_cnx", "v2_ctx_set_s_l3"],
           "crop": ["v2_ctx_noctx", "v2_ctx_noctx_s_cnx"]}


def ensemble(names, idx):
    acc = []
    for m in names:
        d = glob.glob(str(OUT.parent / "Checkpoints" / "final" / f"{m}__*" / "final_0"))[0]
        for s in SEEDS:
            z = np.load(f"{d}/seed_{s}/preds_eval.npz")
            pos = {r: k for k, r in enumerate(z["eval_idx"])}
            acc.append(z["eval_probs"][[pos[i] for i in idx]])
    return np.mean(acc, 0).argmax(1)


def rgb(c):
    return tuple(v / 255 for v in COL[c])


PRIVACY_SCALE, PRIVACY_MIN, BG = 2.5, 40, 235   # skin window around each lesion; everything else is blanked


def anonymize(img, rows):
    """Keep only the skin around each lesion (box enlarged 2.5x, at least 40 px) and blank the rest, then crop to the
    lesion area, so no face (eyes, full face) is identifiable. Returns the image and the (x, y) crop offset."""
    H, W = img.shape[:2]
    keep = np.zeros((H, W), bool)
    for r in rows.itertuples():
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        hw = max((r.x2 - r.x1) * PRIVACY_SCALE, PRIVACY_MIN) / 2
        hh = max((r.y2 - r.y1) * PRIVACY_SCALE, PRIVACY_MIN) / 2
        keep[max(int(cy - hh), 0):min(int(cy + hh), H), max(int(cx - hw), 0):min(int(cx + hw), W)] = True
    out = np.full_like(img, BG)
    out[keep] = img[keep]
    ys, xs = np.nonzero(keep)
    m = 12
    x0, x1, y0, y1 = max(xs.min() - m, 0), min(xs.max() + m, W), max(ys.min() - m, 0), min(ys.max() + m, H)
    return out[y0:y1, x0:x1], (x0, y0)


def panel(ax, img, rows, labels, truth, title, off=(0, 0)):
    ax.imshow(img)
    ox, oy = off
    for (r, lab, t) in zip(rows.itertuples(), labels, truth):
        ok = lab == t
        w, h = r.x2 - r.x1, r.y2 - r.y1
        ax.add_patch(mpatches.Rectangle((r.x1 - ox, r.y1 - oy), w, h, fill=False, ec=rgb(CLASSES[lab]),
                                        lw=1.6 if ok else 1.4, ls="-" if ok else (0, (2, 1))))
        if not ok:
            ax.plot(r.x1 + w - ox, r.y1 - oy, marker="x", color="red", ms=5, mew=1.5)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    te = df[df.fold == 0]
    idx = te.index.values
    T = te.assign(ctx=ensemble(MEMBERS["context"], idx), crop=ensemble(MEMBERS["crop"], idx))
    T["fixed"] = (T.ctx == T["class"]) & (T.crop != T["class"])
    T["broken"] = (T.crop == T["class"]) & (T.ctx != T["class"])
    g = (T.groupby("image_path").agg(fixed=("fixed", "sum"), broken=("broken", "sum"), n=("class", "size"),
                                     grp=("group", "first")).reset_index())
    g = g[g.n >= 3]
    top = g.sort_values(["fixed", "n", "image_path"], ascending=[False, False, True]).drop_duplicates("grp")
    pick = list(top.image_path.head(2))
    bad = g[~g.grp.isin(top.head(2).grp)].sort_values(["broken", "n", "image_path"], ascending=[False, False, True])
    pick.append(bad.image_path.iloc[0])
    info = g.set_index("image_path").loc[pick]
    print(info[["fixed", "broken", "n"]])

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 7.6))
    for r, path in enumerate(pick):
        rows = T[T.image_path == path]
        img, off = anonymize(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), rows)
        truth = rows["class"].values
        acc_c = np.mean(rows.crop.values == truth)
        acc_x = np.mean(rows.ctx.values == truth)
        tag = "context fixes most errors" if r < 2 else "context causes most errors"
        panel(ax[r, 0], img, rows, truth, truth, f"({'abc'[r]}) Expert labels, n={len(rows)}\n[{tag}]", off)
        panel(ax[r, 1], img, rows, rows.crop.values, truth, f"Crop-only ensemble\n{acc_c:.0%} correct", off)
        panel(ax[r, 2], img, rows, rows.ctx.values, truth, f"Context ensemble\n{acc_x:.0%} correct", off)
    handles = [mpatches.Patch(facecolor="none", edgecolor=rgb(c), lw=2, label=c) for c in CLASSES]
    handles += [plt.Line2D([], [], color="gray", ls=(0, (2, 1)), marker="x", mec="red", label="wrong prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig14_qualitative.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig14_qualitative.pdf", bbox_inches="tight")
    print("saved fig14_qualitative")


if __name__ == "__main__":
    main()
