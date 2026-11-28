"""Step 19: duplicate-safe split (v2) for the next training round. features.csv is NOT changed.

s18 found the same photo (or near-identical shots) under different file names in different groups. Here every
s18 duplicate cluster (>= 50 SIFT inliers) is put into ONE fold:
  - a cluster with any training group (folds 1-4) goes to the training fold holding most of its ROIs, so the
    8 contaminated test groups move into training and the v2 test set is a subset of the v1 test set;
  - a cluster inside training is merged into one fold too, so the CV folds are duplicate-free as well.

  python s19_split_v2.py   -> outputs/split_v2.csv (group, cluster, fold_v1, fold_v2, moved)
"""
import pandas as pd

from common import CLASSES, HOLDOUT_FOLD, OUT

SRC = OUT / "diagnose" / "internal_dupes" / "groups.csv"


def main():
    f = pd.read_csv(OUT / "features.csv", usecols=["group", "fold", "class"])
    cl = pd.read_csv(SRC).set_index("group").cluster
    n = f.groupby(["group", "fold"]).size().rename("rois").reset_index()
    n["cluster"] = n.group.map(cl)
    assert n.cluster.notna().all() and n.group.is_unique
    fold2 = {}
    for _, g in n.groupby("cluster"):
        tr = g[g.fold != HOLDOUT_FOLD]
        target = tr.groupby("fold").rois.sum().idxmax() if len(tr) else HOLDOUT_FOLD
        fold2.update({x: target for x in g.group})
    out = n.rename(columns={"fold": "fold_v1"})
    out["fold_v2"] = out.group.map(fold2)
    out["moved"] = out.fold_v1 != out.fold_v2
    out[["group", "cluster", "fold_v1", "fold_v2", "moved", "rois"]].to_csv(OUT / "split_v2.csv", index=False)

    f["fold_v2"] = f.group.map(fold2)
    print(out[out.moved].to_string(index=False))
    for col in ("fold", "fold_v2"):
        t = f[f[col] == HOLDOUT_FOLD]
        print(f"{col}: test {t.group.nunique()} groups / {len(t)} ROIs | "
              + ", ".join(f"{c} {(t['class'] == k).sum()}" for k, c in enumerate(CLASSES)))
    assert set(f.loc[f.fold_v2 == HOLDOUT_FOLD, "group"]) <= set(f.loc[f.fold == HOLDOUT_FOLD, "group"])
    multi = out.groupby("cluster").fold_v2.nunique()
    assert (multi == 1).all(), "a duplicate cluster still spans folds"
    print(f"-> {OUT / 'split_v2.csv'}: {out.moved.sum()} groups moved; every duplicate cluster in one fold")


if __name__ == "__main__":
    main()
