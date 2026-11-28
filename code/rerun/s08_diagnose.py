"""Step 8 (Phase 0): diagnose errors on the grouped CV folds 1-4 only (the test fold 0 is never read).

Out-of-fold predictions from a logistic regression on frozen ConvNeXt-T embeddings + the 7 GWO-PSO features,
then: confusion matrix, per-class error modes by lesion size and Roboflow split, a gallery of the most
confident errors, and a confident-learning (cleanlab) label-issue audit.
Outputs: outputs/diagnose/
"""
import json

import cv2
import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from common import CLASSES, EMB, OUT
from s04_models import metrics

DIAG = OUT / "diagnose"
DIAG.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(OUT / "features.csv")
    dev = np.flatnonzero(df["fold"].values != 0)
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    X = np.hstack([np.load(EMB / "convnext_tiny.npy"), df[sel].values]).astype(np.float32)
    y, f = df["class"].values, df["fold"].values
    oof = np.zeros((len(df), len(CLASSES)), np.float32)
    for k in (1, 2, 3, 4):
        tr, ev = np.flatnonzero((f != 0) & (f != k)), np.flatnonzero(f == k)
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X[tr]), y[tr])
        oof[ev] = lr.predict_proba(sc.transform(X[ev]))
        print(f"fold {k} done", flush=True)
    np.save(DIAG / "oof_probs_convnext_lr.npy", oof)
    p = oof[dev].argmax(1)
    m = metrics(y[dev], p)
    print("OOF (folds 1-4) acc %.4f mF1 %.4f" % (m["accuracy"], m["macro_f1"]))

    cm = confusion_matrix(y[dev], p, labels=range(len(CLASSES)))
    cmn = pd.DataFrame(cm / cm.sum(1, keepdims=True), index=CLASSES, columns=CLASSES).round(3)
    cmn.to_csv(DIAG / "confusion_rownorm.csv")
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(DIAG / "confusion_counts.csv")
    print("\nrow-normalised confusion (true rows -> predicted cols):\n", cmn)

    d = df.iloc[dev].copy()
    d["pred"], d["correct"] = p, p == y[dev]
    d["side"] = np.sqrt(d.roi_w * d.roi_h)
    d["size_bin"] = pd.cut(d.side, [0, 16, 24, 32, 64, 1000], labels=["<16", "16-24", "24-32", "32-64", ">=64"])
    rec = d.groupby(["class", "size_bin"], observed=True)["correct"].agg(["mean", "size"]).round(3)
    rec.index = rec.index.set_levels([CLASSES[i] for i in rec.index.levels[0]], level=0)
    rec.to_csv(DIAG / "recall_by_class_size.csv")
    split = d.groupby(["class", "split_rf"])["correct"].mean().unstack().round(3)
    split.index = [CLASSES[i] for i in split.index]
    split.to_csv(DIAG / "recall_by_roboflow_split.csv")
    print("\nrecall by class x Roboflow split (train = augmented copies):\n", split)

    issues = find_label_issues(y[dev], oof[dev], return_indices_ranked_by="self_confidence")
    iss = d.iloc[issues][["image_path", "x1", "y1", "x2", "y2", "class", "pred"]].copy()
    iss["given"], iss["suggested"] = [CLASSES[c] for c in iss["class"]], [CLASSES[c] for c in iss["pred"]]
    iss["p_given"] = oof[dev][issues, y[dev][issues]].round(3)
    iss.drop(columns=["class", "pred"]).to_csv(DIAG / "label_issues_cleanlab.csv")
    by = iss.groupby(["given", "suggested"]).size().sort_values(ascending=False)
    print(f"\ncleanlab flagged {len(issues)} / {len(dev)} dev ROIs ({len(issues) / len(dev):.1%}); top pairs:\n",
          by.head(10))
    json.dump({"oof": {k: round(v, 4) for k, v in m.items()}, "n_label_issues": int(len(issues)),
               "label_issue_pairs": {f"{a}->{b}": int(n) for (a, b), n in by.items()}},
              open(DIAG / "summary.json", "w"), indent=2)

    for c, name in enumerate(CLASSES):  # gallery: 40 most confident errors per true class, with 3x context
        e = d[(d["class"] == c) & ~d["correct"]].copy()
        e["conf"] = oof[e.index.values, e["pred"].values]
        tiles = []
        for r in e.sort_values("conf", ascending=False).head(40).itertuples():
            img = cv2.imread(r.image_path)
            cx, cy, s = (r.x1 + r.x2) // 2, (r.y1 + r.y2) // 2, int(max(r.x2 - r.x1, r.y2 - r.y1) * 1.5) + 8
            tile = img[max(0, cy - s):cy + s, max(0, cx - s):cx + s].copy()
            ox, oy = max(0, cx - s), max(0, cy - s)
            cv2.rectangle(tile, (r.x1 - ox, r.y1 - oy), (r.x2 - ox, r.y2 - oy), (0, 255, 0), 1)
            tile = cv2.resize(tile, (160, 160))
            cv2.putText(tile, CLASSES[r.pred][:9], (3, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            tiles.append(tile)
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
            grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
            cv2.imwrite(str(DIAG / f"errors_{name}.jpg"), grid)
    print("gallery saved to", DIAG)


if __name__ == "__main__":
    main()
