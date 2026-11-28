"""Step 50: end-to-end test of the app pipeline (detector + Plan A classifier) and explainability figures.

Pre-specified in outputs/results/prereg_explain_e2e.json (written before the run). Test fold 0 is scored ONCE for
the end-to-end pipeline; nothing is selected on it. Explanations use the hand boxes (the paper model as evaluated).

  python s50_explain.py e2e       -> outputs/results/e2e_test.json, e2e_test_per_class.csv, e2e_matches.csv
  python s50_explain.py explain   -> outputs/results/explain_occlusion.csv, explain_influence.csv
  python s50_explain.py figures   -> Doc/paper/figures/fig9..fig12 (.png 300 dpi + .pdf)
"""
import glob
import hashlib
import json
import sys

import cv2
import numpy as np
import pandas as pd

from common import CLASSES, OUT, ROOT, apply_split
from s04_models import metrics

sys.path.insert(0, str(ROOT / "app"))
import lesion_pipeline as LP  # noqa: E402

RES = OUT / "results"
FIG = ROOT / "Doc" / "paper" / "figures"
PREREG = RES / "prereg_explain_e2e.json"
CONF = 0.10


def test_set():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    return df[df.fold == 0]


def hand_boxes(rows, conf=False):
    return [(int(r.x1), int(r.y1), int(r.x2), int(r.y2)) + ((1.0,) if conf else ()) for r in rows.itertuples()]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    return inter / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


def match(hand, det, thr):
    """Greedy one-to-one matching by IoU (highest first)."""
    pairs = sorted(((iou(h, d), i, j) for i, h in enumerate(hand) for j, d in enumerate(det)), reverse=True)
    used_d, out = set(), {}
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in out and j not in used_d:
            out[i] = j
            used_d.add(j)
    return out


def stored_hand_probs(idx):
    """Plan A ensemble probabilities on the hand boxes (stored s22 predictions; the app reproduces them exactly)."""
    acc = []
    for m in LP.MEMBERS:
        d = glob.glob(str(LP.RERUN / "Checkpoints" / "final" / f"{m}__*" / "final_0"))[0]
        for s in LP.SEEDS:
            z = np.load(f"{d}/seed_{s}/preds_eval.npz")
            pos = {r: k for k, r in enumerate(z["eval_idx"])}
            acc.append(z["eval_probs"][[pos[i] for i in idx]])
    return np.mean(acc, 0)


# ------------------------------------------------------------------------------------------------ end-to-end
def e2e():
    out_f = RES / "e2e_test.json"
    assert not out_f.exists(), "the end-to-end test is run once"
    prereg = json.load(open(PREREG))
    assert prereg["fixed_choices"]["detector_confidence"] == CONF
    te = test_set()
    pipe = LP.Pipeline()
    print("detector:", LP.DETECTOR, "imgsz", LP.DET_IMGSZ, flush=True)
    rows, n_det = [], 0
    for n, (path, g) in enumerate(te.groupby("image_path", sort=True)):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        res = pipe.run(img, conf=CONF)
        det = [b[:4] for b in res["boxes"]]
        n_det += len(det)
        hand = hand_boxes(g)
        m50, m30 = match(hand, det, 0.5), match(hand, det, 0.3)
        for i, (row, r) in enumerate(zip(g.index, g.itertuples())):
            j = m50.get(i)
            rows.append({"row": row, "image_path": path, "size": float(np.sqrt(r.roi_w * r.roi_h)),
                         "matched50": j is not None, "matched30": i in m30,
                         "pred_det": int(res["P"][j].argmax()) if j is not None else -1})
        if n % 50 == 0:
            print(f"  {n} photos", flush=True)
    M = pd.DataFrame(rows)
    M["true"] = te.loc[M.row, "class"].values
    M["pred_hand"] = stored_hand_probs(M.row.values).argmax(1)
    q = np.quantile(M["size"], [1 / 3, 2 / 3])
    M["size_bin"] = np.digitize(M["size"], q)
    M.to_csv(RES / "e2e_matches.csv", index=False)

    per = []
    for k, c in enumerate(CLASSES):
        s = M[M.true == k]
        sm = s[s.matched50]
        per.append({"class": c, "lesions": len(s), "det_recall_iou50": round(s.matched50.mean(), 4),
                    "det_recall_iou30": round(s.matched30.mean(), 4), "matched": len(sm),
                    "acc_matched_detector_box": round((sm.pred_det == k).mean(), 4) if len(sm) else None,
                    "acc_matched_hand_box": round((sm.pred_hand == k).mean(), 4) if len(sm) else None})
    pd.DataFrame(per).to_csv(RES / "e2e_test_per_class.csv", index=False)
    mt = M[M.matched50]
    keep = ("accuracy", "macro_f1", "weighted_f1")
    md, mh = metrics(mt.true.values, mt.pred_det.values), metrics(mt.true.values, mt.pred_hand.values)
    summary = {
        "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
        "detector": str(LP.DETECTOR), "detector_imgsz": LP.DET_IMGSZ, "confidence": CONF,
        "images": int(te.image_path.nunique()), "hand_lesions": len(M), "detections": n_det,
        "detection": {"recall_iou50": round(M.matched50.mean(), 4), "recall_iou30": round(M.matched30.mean(), 4),
                      "precision_iou50": round(M.matched50.sum() / max(n_det, 1), 4),
                      "recall_iou50_by_size_tercile": [round(M[M.size_bin == b].matched50.mean(), 4)
                                                       for b in range(3)],
                      "size_tercile_edges_px": [round(float(v), 1) for v in q]},
        "matched_lesions": {"n": len(mt),
                            "detector_boxes": {k: round(md[k], 4) for k in keep},
                            "hand_boxes_same_lesions": {k: round(mh[k], 4) for k in keep}},
        "end_to_end_accuracy_missed_counted_wrong": round(((M.pred_det == M.true) & M.matched50).mean(), 4)}
    json.dump(summary, open(out_f, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(per).to_string(index=False))


# ------------------------------------------------------------------------------------------------ explanations
def explain():
    """Occlusion contributions and leave-one-out influence for every test lesion (hand boxes)."""
    te = test_set()
    pipe = LP.Pipeline()
    blocks = {}
    for m in LP.MEMBERS:
        for name, cols in pipe.blocks(m).items():
            blocks.setdefault(name, {})[m] = cols
    occ_rows, infl_rows = [], []
    for n, (path, g) in enumerate(te.groupby("image_path", sort=True)):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        res = pipe.run(img, boxes=hand_boxes(g, conf=True))
        P, idx = res["P"], g.index.values
        k = P.argmax(1)
        for i in range(len(idx)):
            rec = {"row": idx[i], "pred": int(k[i])}
            for name, per_m in blocks.items():
                p = pipe.probs(res["Xs"], occlude={m: (i, c) for m, c in per_m.items()})[i, k[i]]
                rec[name] = float(P[i, k[i]] - p)
            occ_rows.append(rec)
        best, bestj = np.zeros(len(idx)), -np.ones(len(idx), int)
        if len(idx) > 1:
            for j in range(len(idx)):
                keep = [t for t in range(len(idx)) if t != j]
                Pm = pipe.probs(res["Xs"], keep=keep)
                for pos, i in enumerate(keep):
                    d = P[i, k[i]] - Pm[pos, k[i]]
                    if abs(d) > abs(best[i]):
                        best[i], bestj[i] = d, j
        for i in range(len(idx)):
            infl_rows.append({"row": idx[i], "pred": int(k[i]), "n_lesions": len(idx), "max_influence": best[i],
                              "from_row": int(idx[bestj[i]]) if bestj[i] >= 0 else -1})
        if n % 50 == 0:
            print(f"  {n} photos", flush=True)
    pd.DataFrame(occ_rows).to_csv(RES / "explain_occlusion.csv", index=False)
    pd.DataFrame(infl_rows).to_csv(RES / "explain_influence.csv", index=False)
    print("saved explain_occlusion.csv, explain_influence.csv")


# ------------------------------------------------------------------------------------------------ figures
def save(fig, name):
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


def rgb01(c):
    return tuple(v / 255 for v in LP.COLORS[c])


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor="none", edgecolor=rgb01(c), linewidth=2.5, label=c) for c in CLASSES]


def cam_overlay(crop, cam):
    cam = np.clip(cam, 0, 1)  # cubic upsampling overshoots below 0; unclipped values wrap to bright red in uint8
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.55 * crop + 0.45 * heat).astype(np.uint8)


def privacy_crop(imgs, boxes, up=2, scale=2.5, min_side=40, bg=235, margin=24):
    """Keep only the skin around the given boxes (each enlarged 2.5x, at least 40 px of the photo) in every image, blank
    the rest and crop to that area, so no face is identifiable. `imgs` are LP.draw outputs (upscaled `up`x, all one
    size); boxes are in photo pixels (x1, y1, x2, y2, ...)."""
    H, W = imgs[0].shape[:2]
    assert all(im.shape[:2] == (H, W) for im in imgs)
    keep = np.zeros((H, W), bool)
    for b in boxes:
        cx, cy = up * (b[0] + b[2]) / 2, up * (b[1] + b[3]) / 2
        hw = up * max((b[2] - b[0]) * scale, min_side) / 2
        hh = up * max((b[3] - b[1]) * scale, min_side) / 2
        keep[max(int(cy - hh), 0):min(int(cy + hh), H), max(int(cx - hw), 0):min(int(cx + hw), W)] = True
    ys, xs = np.nonzero(keep)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, W)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, H)
    out = []
    for im in imgs:
        o = np.full_like(im, bg)
        o[keep] = im[keep]
        out.append(o[y0:y1, x0:x1])
    return out, (x0, y0)


def photo_result(pipe, te, path):
    rows = te[te.image_path == path]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return rows, pipe.run(img, boxes=hand_boxes(rows, conf=True)), img


def figures(which=("9", "10", "11", "12")):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    te = test_set()
    pipe = LP.Pipeline()
    Ph = stored_hand_probs(te.index.values)
    T = te.assign(pred=Ph.argmax(1), p=Ph.max(1))

    # ---- fig9: expert boxes vs app output on 3 test photos (rule: most distinct labels, most lesions, name)
    # Privacy: both panels show only the skin around the expert and detected boxes (no identifiable face).
    g = (te.groupby("image_path").agg(k=("class", "nunique"), n=("class", "size"), grp=("group", "first"))
         .reset_index().sort_values(["k", "n", "image_path"], ascending=[False, False, True])
         .drop_duplicates("grp"))
    if "9" in which:
        fig, ax = plt.subplots(3, 2, figsize=(7.2, 10.8))
        for r, path in enumerate(g.image_path.head(3)):
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            rows = te[te.image_path == path]
            res = pipe.run(img, conf=CONF)
            left = LP.draw(img, hand_boxes(rows), np.eye(6)[rows["class"].values], names=False)
            right = LP.draw(res["img"], res["boxes"], res["P"], names=False)  # empty boxes: plain upscaled photo
            (left, right), _ = privacy_crop([left, right], hand_boxes(rows) + list(res["boxes"]))
            ax[r, 0].imshow(left)
            ax[r, 1].imshow(right)
            ax[r, 0].set_title(f"({'abc'[r]}) Expert boxes and labels (n={len(rows)})", fontsize=9)
            ax[r, 1].set_title(f"App: detected + predicted (n={len(res['boxes'])})", fontsize=9)
            for a in ax[r]:
                a.axis("off")
        fig.legend(handles=legend_handles(), loc="lower center", ncol=6, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        save(fig, "fig9_app_detection")
    if "10" not in which:
        return figures_11_12(plt, te, pipe, which)

    # ---- fig10: Grad-CAM (rule: per class the most confident correct lesion; top error for blackhead/darkspot)
    ex = []
    for k, c in enumerate(CLASSES):
        ok = T[(T["class"] == k) & (T.pred == k)].sort_values("p", ascending=False, kind="stable")
        if len(ok):
            ex.append((ok.index[0], f"{c}: correct, p={ok.p.iloc[0]:.2f}"))
    for c in ("blackhead", "darkspot"):
        k = CLASSES.index(c)
        bad = T[(T["class"] == k) & (T.pred != k)].sort_values("p", ascending=False, kind="stable")
        if len(bad):
            ex.append((bad.index[0], f"{c}: predicted {CLASSES[bad.pred.iloc[0]]}, p={bad.p.iloc[0]:.2f}"))
    fig, ax = plt.subplots(len(ex), 4, figsize=(7.2, 1.9 * len(ex)))
    cols = ["Lesion crop", "Grad-CAM (lesion)", "Surrounding skin", "Grad-CAM (surroundings)"]
    for r, (row, title) in enumerate(ex):
        rows, res, _ = photo_result(pipe, te, te.loc[row, "image_path"])
        i = list(rows.index).index(row)
        cams = pipe.gradcam(res, i)
        imgs = [res["crops"]["tight13"][i], cam_overlay(res["crops"]["tight13"][i], cams["tight13"]),
                res["crops"]["ctx25"][i], cam_overlay(res["crops"]["ctx25"][i], cams["ctx25"])]
        for c, im in enumerate(imgs):
            ax[r, c].imshow(im)
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=9)
        ax[r, 0].set_ylabel(title.replace(": ", ":\n"), fontsize=8, rotation=0, ha="right", va="center")
    fig.tight_layout()
    save(fig, "fig10_gradcam")
    figures_11_12(plt, te, pipe, which)


def figures_11_12(plt, te, pipe, which):
    if "11" in which:
        fig11(plt, te, pipe)
    if "12" in which:
        fig12(plt)


def fig11(plt, te, pipe):
    # ---- fig11: context influence (rule: lesion with the largest single-neighbour influence) + per-class mean
    # Privacy: panel (a) shows only the skin around the lesions of the photograph (no identifiable face).
    infl = pd.read_csv(RES / "explain_influence.csv").set_index("row")
    target = infl.max_influence.abs().sort_values(ascending=False, kind="stable").index[0]
    rows, res, img = photo_result(pipe, te, te.loc[target, "image_path"])
    i = list(rows.index).index(target)
    lo = pipe.context_influence(res, i)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    (shown,), _ = privacy_crop([LP.draw(res["img"], res["boxes"], res["P"], highlight=i, names=False)], res["boxes"])
    ax[0].imshow(shown)
    k = int(res["P"][i].argmax())
    ax[0].set_title(f"(a) Target lesion #{i} (thick box, predicted {CLASSES[k]})\n"
                    f"and the effect of removing each neighbour", fontsize=8)
    ax[0].axis("off")
    txt = "\n".join(f"#{j} {CLASSES[int(res['P'][j].argmax())]}: {v:+.3f}" for j, v in lo[:3])
    ax[0].text(0.5, -0.04, "Δp(" + CLASSES[k] + ") if removed:\n" + txt, transform=ax[0].transAxes, fontsize=7,
               color="white", va="top", ha="center", bbox=dict(facecolor="black", alpha=0.6, pad=2))
    multi = infl[infl.n_lesions > 1]
    mean_abs = multi.groupby("pred").max_influence.apply(lambda s: s.abs().mean()).reindex(range(6))
    ax[1].barh([CLASSES[c] for c in range(6)], mean_abs.values, color=[rgb01(c) for c in CLASSES],
               edgecolor="black", linewidth=0.5)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("mean |Δp| from the most influential neighbour")
    ax[1].set_title(f"(b) Context influence per predicted class\n(all test lesions in multi-lesion photos, "
                    f"n={len(multi)})", fontsize=8)
    fig.tight_layout()
    save(fig, "fig11_context_influence")


def fig12(plt):
    # ---- fig12: occlusion contribution per input block x predicted class (all test lesions)
    occ = pd.read_csv(RES / "explain_occlusion.csv")
    blocks = [c for c in occ.columns if c not in ("row", "pred")]
    H = occ.groupby("pred")[blocks].mean().reindex(range(6))
    order = H.mean().sort_values(ascending=False).index
    H = H[order]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    im = ax.imshow(H.values, cmap="viridis", aspect="auto")
    ax.set_yticks(range(6), [f"{CLASSES[c]} (n={int((occ.pred == c).sum())})" for c in range(6)])
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    for (a, b), v in np.ndenumerate(H.values):
        ax.text(b, a, f"{v:.3f}", ha="center", va="center", fontsize=7,
                color="white" if v < H.values.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="mean drop in p(predicted class)")
    ax.set_title("Input-block contributions (occlusion to training mean), all test lesions", fontsize=9)
    fig.tight_layout()
    save(fig, "fig12_input_contributions")


if __name__ == "__main__":
    {"e2e": e2e, "explain": explain, "figures": figures,
     "privacy": lambda: figures(("9", "11"))}[sys.argv[1]]()  # redraw only the photo figures 9 and 11
