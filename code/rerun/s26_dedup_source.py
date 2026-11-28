"""Step 26: duplicate check for a downloaded training source (external/raw/<name>), with the s17 rule.

A photo is dropped if it is the same photograph (>= 50 SIFT + RANSAC inliers, as-is or mirrored) as any of our
photos or any kept Facial Skin photo (its held-out half is the external test). Candidates per photo: nearest pHash
and the TOPK nearest DINOv2 neighbours (orientation-invariant), as in s17. Copies inside the source (same Roboflow
source name, or verified neighbours) are clustered and the most upright copy is kept. ACNE04-named files (levle*)
are dropped (decision 2026-10-29: no ACNE04 photos in added training data).

  python s26_dedup_source.py barely_mirror -> external/sources/<name>/{dedup.csv, review_removed.jpg, dedup.txt}
"""
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import DATA, ROOT, source_group
from s17_external_dedup import COS_MIN, TOPK, Sift, embed, hamming, list_images, montage, phash

RAW = {"barely_mirror": ROOT / "external" / "raw" / "barely_mirror" / "v2",
       "tan_nhang": ROOT / "external" / "raw" / "tan_nhang" / "v1",
       "eastwest_acne": ROOT / "external" / "raw" / "eastwest_acne" / "v13"}
SOURCES = ROOT / "external" / "sources"


def main(name, min_inliers=50):
    out = SOURCES / name
    out.mkdir(parents=True, exist_ok=True)
    src = list_images(RAW[name])
    ref = list_images(DATA) + sorted((ROOT / "external" / "data" / "facial_skin_ycphacks" / "images").iterdir())
    n_ours = len(list_images(DATA))
    print(f"{name}: {len(src)} images | reference: {n_ours} ours + {len(ref) - n_ours} Facial Skin", flush=True)
    H_s, H_r = np.stack([phash(p) for p in src]), np.stack([phash(p) for p in ref])
    (E_s, R_s), (E_r, R_r) = embed(src), embed(ref)
    sift = Sift()
    ham, cos = hamming(H_s, H_r), E_s @ E_r.T
    rows, removed = [], []
    for k, p in enumerate(src):
        cand = {int(ham[k].argmin())} | {int(j) for j in np.argsort(-cos[k])[:TOPK] if cos[k, j] >= COS_MIN}
        n_inl, j = max((sift.inliers(p, ref[j]), j) for j in cand)
        dup = n_inl >= min_inliers
        rows.append({"file": str(p), "source_name": source_group(p.name), "nearest_ref": ref[j].name,
                     "ref_kind": "ours" if j < n_ours else "facial_skin", "inliers": n_inl,
                     "phash_bits": int(ham[k, j]), "cosine": round(float(cos[k, j]), 4), "dup_of_ref": dup,
                     "acne04_name": source_group(p.name).startswith("levle")})
        if dup:
            removed.append((p, ref[j], f"{n_inl} inl", n_inl))
        if k % 200 == 0:
            print(f"  verified {k}/{len(src)}", flush=True)
    rep = pd.DataFrame(rows)

    # copies inside the source
    n, ce = len(src), E_s @ E_s.T
    np.fill_diagonal(ce, -1)
    codes = rep.source_name.astype("category").cat.codes.values
    edges = set()
    for c in np.unique(codes):
        idx = np.flatnonzero(codes == c)
        edges |= {(int(idx[0]), int(j)) for j in idx[1:]}
    for i in range(n):
        for j in np.argsort(-ce[i])[:TOPK]:
            if ce[i, j] >= COS_MIN and (min(i, j), max(i, j)) not in edges and \
                    sift.inliers(src[i], src[j]) >= min_inliers:
                edges.add((min(i, j), max(i, j)))
    ii, jj = (np.array(x) for x in zip(*edges)) if edges else (np.array([], int), np.array([], int))
    _, rep["cluster"] = connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)), directed=False)
    rep["cluster_size"] = rep.groupby("cluster").file.transform("size")
    bad = set(rep.loc[rep.dup_of_ref | rep.acne04_name, "cluster"])  # a cluster touching ours / FS / ACNE04 goes whole
    upright = R_r[:n_ours].mean(0) / np.linalg.norm(R_r[:n_ours].mean(0))
    rep["upright_score"] = (R_s @ upright).round(4)
    best = rep.sort_values(["upright_score", "file"], ascending=[False, True]).drop_duplicates("cluster").index
    rep["keep"] = ~rep.cluster.isin(bad) & rep.index.isin(best)
    rep.to_csv(out / "dedup.csv", index=False)
    montage([t[:3] for t in sorted(removed, key=lambda t: t[3])], out / "review_removed.jpg",
            f"REMOVED (weakest first): {name} (left) vs ours / Facial Skin (right)")
    txt = (f"{name}: {n} images = {rep.cluster.nunique()} distinct photos | same photo as ours "
           f"{(rep.dup_of_ref & (rep.ref_kind == 'ours')).sum()}, as Facial Skin "
           f"{(rep.dup_of_ref & (rep.ref_kind == 'facial_skin')).sum()} | ACNE04-named {rep.acne04_name.sum()} | "
           f"kept photos {rep.keep.sum()} (largest copy cluster {rep.cluster_size.max()})")
    (out / "dedup.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
