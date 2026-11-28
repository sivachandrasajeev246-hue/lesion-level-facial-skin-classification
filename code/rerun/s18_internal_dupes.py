"""Step 18: hidden copies inside OUR dataset that cross the train/test split.

The grouped split groups Roboflow copies by source file name (common.source_group). The same photograph uploaded
under two different names therefore forms two groups, which can land on both sides of the split. This finds them
with the s17 duplicate rule (DINOv2 / pHash candidates from different groups, verified by SIFT + RANSAC):
  >= 50 inliers   same photograph or a near-identical shot of the same person (the s17 rule)
  >= 150 inliers  the same photograph (our Roboflow copies have median 178)
Linked groups are merged into "true photo" clusters; a test group is contaminated when its cluster also holds a
training group (folds 1-4). The final models (s14) and baselines are then re-scored on the clean test subset.

  python s18_internal_dupes.py
    -> outputs/diagnose/internal_dupes/{pairs.csv, groups.csv, review_cross_split.jpg, rescore.csv, summary.txt}
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import CLASSES, OUT, SEEDS
from s04_models import RES, Data, cluster_bootstrap, metrics, run
from s14_final import PREREG, seed_probs
from s17_external_dedup import COS_MIN, PHASH_MAX, TOPK, Sift, embed, hamming, montage, phash

DST = OUT / "diagnose" / "internal_dupes"
SAME_PHOTO = 150


def find_pairs(paths, grp, min_inliers):
    """Verified cross-group pairs: one row per group pair (best image pair of up to 3 candidates)."""
    E, _ = embed(paths)
    H = np.stack([phash(p) for p in paths])
    cos, ham = E @ E.T, hamming(H, H)
    same = grp[:, None] == grp[None]
    cos[same], ham[same] = -1, 255
    cand = {}
    for i in range(len(paths)):
        js = [int(j) for j in np.argsort(-cos[i])[:TOPK] if cos[i, j] >= COS_MIN]
        if ham[i].min() <= PHASH_MAX:
            js.append(int(ham[i].argmin()))
        for j in js:
            key = (min(grp[i], grp[j]), max(grp[i], grp[j]))
            cand.setdefault(key, set()).add((min(i, j), max(i, j)))
    print(f"{len(cand)} candidate group pairs", flush=True)
    sift, rows = Sift(), []
    for n, ((ga, gb), pairs) in enumerate(sorted(cand.items())):
        best = max(((sift.inliers(paths[i], paths[j]), i, j) for i, j in
                    sorted(pairs, key=lambda t: -cos[t])[:3]))
        inl, i, j = best
        rows.append({"group_a": ga, "group_b": gb, "img_a": str(paths[i]), "img_b": str(paths[j]), "inliers": inl,
                     "cosine": round(float(cos[i, j]), 4), "phash_bits": int(ham[i, j])})
        if len(sift.cache) > 1500:
            sift.cache.clear()
        if n % 200 == 0:
            print(f"  verified {n}/{len(cand)}", flush=True)
    pairs = pd.DataFrame(rows)
    return pairs[pairs.inliers >= min_inliers].reset_index(drop=True)


def contaminated(pairs, groups, fold_of, thr):
    """Test groups whose duplicate cluster (edges with >= thr inliers) also contains a training group."""
    code = {g: k for k, g in enumerate(groups)}
    e = pairs[pairs.inliers >= thr]
    ii, jj = e.group_a.map(code).values, e.group_b.map(code).values
    _, cl = connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(groups),) * 2), directed=False)
    g = pd.DataFrame({"group": groups, "cluster": cl, "fold": [fold_of[x] for x in groups]})
    has_train = g.groupby("cluster").fold.apply(lambda f: (f != 0).any())
    return set(g[(g.fold == 0) & g.cluster.map(has_train)].group), g


def rescore(D, keep, label):
    """Final models and baselines on the test ROIs in `keep` (bool over test ROIs)."""
    y = D.y[D.te][keep]
    groups = D.df.loc[D.te, "group"].values[keep]
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    _, frozen = run(D, "Full (frozen, paper)", "fusion", "mobilenetv2", sel, keep_preds=True)
    tw = np.load(RES / "tweaks_preds.npz")
    preds = {"Paper model, frozen": frozen[:, keep],
             "Paper model + T1-T5": np.stack([tw[f"T1-T5 + flip TTA (final)|{s}"] for s in SEEDS])[:, keep]}
    ens = {}
    for name, model in json.load(open(PREREG))["models"].items():
        sp = np.mean([seed_probs(m)[1] for m in model["members"]], 0)[:, keep]
        preds[name], ens[name] = sp.argmax(2), sp.mean(0).argmax(1)
    rows = []
    for name, P in preds.items():
        ms = [metrics(y, p) for p in P]
        r = {"test_set": label, "model": name, "n_rois": len(y), "n_groups": len(np.unique(groups)),
             "acc_mean": np.mean([m["accuracy"] for m in ms]), "mF1_mean": np.mean([m["macro_f1"] for m in ms])}
        if name in ens:
            me = metrics(y, ens[name])
            r.update(acc_ens=me["accuracy"], mF1_ens=me["macro_f1"],
                     **{f"f1_{c}": me[f"f1_{c}"] for c in CLASSES})
            b = cluster_bootstrap(y, preds["Paper model + T1-T5"], P, groups)
            r.update(dmF1_vs_T1T5=b["delta_macro_f1"], ci_low=b["ci95_low"], ci_high=b["ci95_high"],
                     p_vs_T1T5=b["p_le_0"])
        rows.append(r)
    return pd.DataFrame(rows)


def main(min_inliers=50):
    DST.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "features.csv", usecols=["image_path", "group", "fold"])
    img = df.drop_duplicates("image_path").reset_index(drop=True)
    fold_of = df.drop_duplicates("group").set_index("group").fold.to_dict()
    paths = [__import__("pathlib").Path(p) for p in img.image_path]
    grp = img.group.values
    print(f"{len(paths)} images in {len(fold_of)} source-name groups", flush=True)

    pairs = find_pairs(paths, grp, min_inliers)
    pairs["fold_a"], pairs["fold_b"] = pairs.group_a.map(fold_of), pairs.group_b.map(fold_of)
    pairs["cross_split"] = (pairs.fold_a == 0) != (pairs.fold_b == 0)
    pairs["tier"] = np.where(pairs.inliers >= SAME_PHOTO, "same photo", "near-identical shot")
    pairs.sort_values("inliers", ascending=False).to_csv(DST / "pairs.csv", index=False)
    x = pairs[pairs.cross_split].sort_values("inliers")
    montage([(r.img_a, r.img_b, f"{r.inliers} inl f{r.fold_a}|f{r.fold_b}") for r in x.itertuples()],
            DST / "review_cross_split.jpg", "CROSS-SPLIT pairs (weakest first): fold of left | right")

    groups = sorted(fold_of)
    D = Data()
    te_groups = D.df.loc[D.te, "group"].values
    lines, tables = [], [rescore(D, np.ones(D.te.sum(), bool), "full test")]
    for thr, tag in [(min_inliers, f">= {min_inliers} inliers (same photo or near-identical shot)"),
                     (SAME_PHOTO, f">= {SAME_PHOTO} inliers (same photo)")]:
        bad, g = contaminated(pairs, groups, fold_of, thr)
        keep = ~np.isin(te_groups, list(bad))
        lines.append(f"{tag}: {len(bad)} of {len(set(te_groups))} test groups have a copy in training "
                     f"-> {(~keep).sum()} of {len(keep)} test ROIs ({(~keep).mean() * 100:.1f}%); "
                     f"classes of removed ROIs {pd.Series(D.y[D.te][~keep]).map(dict(enumerate(CLASSES))).value_counts().to_dict()}")
        if thr == min_inliers:
            g.to_csv(DST / "groups.csv", index=False)
        tables.append(rescore(D, keep, f"clean ({tag})"))
    res = pd.concat(tables, ignore_index=True).round(4)
    res.to_csv(DST / "rescore.csv", index=False)
    head = [f"verified cross-group duplicate pairs: {len(pairs)} (same photo {(pairs.tier == 'same photo').sum()}, "
            f"near-identical {(pairs.tier != 'same photo').sum()}); crossing train/test: {pairs.cross_split.sum()} "
            f"(same photo {(pairs.cross_split & (pairs.tier == 'same photo')).sum()})"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        txt = "\n".join(head + lines + ["", res.to_string(index=False)])
    (DST / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
