"""Sanity check: the app pipeline, given a photo's ORIGINAL hand boxes, must reproduce the stored training-pipeline
features, embeddings and Plan A predictions (preds_eval.npz). No scoring, no selection - a code-equivalence test."""
import glob
import sys

import cv2
import numpy as np
import pandas as pd

from lesion_pipeline import EMB, MEMBERS, OUT, RERUN, SEEDS, Pipeline, apply_split

df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
F2 = pd.read_csv(OUT / "features_v2.csv")
photos = df[df.fold == 0].groupby("image_path").size().sort_values()
paths = [photos.index[len(photos) // 2], photos.index[-1]] if len(sys.argv) < 2 else sys.argv[1:]

stored = {}
for m in MEMBERS:
    d = glob.glob(str(RERUN / "Checkpoints" / "final" / f"{m}__*" / "final_0"))[0]
    for s in SEEDS:
        z = np.load(f"{d}/seed_{s}/preds_eval.npz")
        stored[(m, s)] = dict(zip(z["eval_idx"], z["eval_probs"]))

pipe = Pipeline()
for path in paths:
    rows = df[df.image_path == path]
    boxes = [(r.x1, r.y1, r.x2, r.y2, 1.0) for r in rows.itertuples()]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    res = pipe.run(img, boxes=boxes)
    idx = rows.index.values
    F = res["F"]
    ref = F2.loc[idx, F.columns].reset_index(drop=True)
    rel = (F - ref).abs() / (ref.abs() + 1e-3)
    worst = rel.max().sort_values(ascending=False).head(4)
    print(f"\n{path.split(chr(92))[-1]}: {len(idx)} lesions")
    print("  tabular max rel. diff (worst 4):", worst.round(4).to_dict())
    for k in ["dinov2_s__tight13", "convnext_tiny__ctx25"]:
        a = np.load(EMB / f"{k}.npy", mmap_mode="r")[idx]
        b = pipe.embed(res["crops"])[k]
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        print(f"  {k}: min cosine {cos.min():.5f}")
    P_ref = np.mean([[stored[(m, s)][i] for i in idx] for m in MEMBERS for s in SEEDS], 0)
    print(f"  probs max abs diff {np.abs(res['P'] - P_ref).max():.4f} | same label "
          f"{(res['P'].argmax(1) == P_ref.argmax(1)).mean():.3f}")
