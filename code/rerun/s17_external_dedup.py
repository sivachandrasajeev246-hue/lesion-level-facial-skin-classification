"""Step 17: build the duplicate-free external cohort from the downloaded Roboflow exports.

Sources are only read (never modified):
  Facial Skin v2 (ycphacks24bullets)  YOLOv5 boxes, 19 classes, no augmentation
  skinrednes3 v1 (mariia-korliakova)  PNG semantic masks, 3 augmented copies per photo (flips + 90-degree turns)

Duplicate = the same photograph (possibly renamed, resized, rotated, flipped, re-brightened or warped).
  1. Candidates for every external image: our photo with the same original name, the nearest perceptual hash,
     and the 5 nearest DINOv2 neighbours (orientation-invariant embedding of the centre crop).
  2. Each candidate is VERIFIED geometrically: SIFT matches + RANSAC homography (also against the mirror image).
     A copy of one photograph aligns under one homography; two different shots of a person do not.
     The inlier threshold is calibrated on our own Roboflow copies vs different photos.
Copies inside the external pool are clustered by the same verified rule (plus Roboflow source name), so chains of
look-alike photos are not merged. A cluster touching our data is removed whole; otherwise one upright copy is kept.

  python s17_external_dedup.py
    -> external/cohort/{dedup_report.csv, kept_images.csv, dedup_summary.txt, review_*.jpg}
    -> external/data/<dataset>/{images,labels}/ + data.yaml   (kept photos, YOLO labels in the source's classes;
                                                               skinrednes3 masks converted to one box per blob)
"""
import shutil

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import DATA, IMG_EXTS, ROOT, source_group

EXT = ROOT / "external"
COH, OUTD = EXT / "cohort", EXT / "data"
PHASH_MAX = 10
TOPK, COS_MIN = 5, 0.80  # DINOv2 candidates per image
MIN_BLOB = 16  # px; smaller mask blobs are annotation specks, not lesions
DATASETS = {"facial_skin_ycphacks": (ROOT / "Facial Skin.v2i.yolov5pytorch", "yolo"),
            "skinrednes3": (ROOT / "skinrednes3.v1i.png-mask-semantic", "mask")}


# ---------- dataset readers ----------
def list_images(root, fmt="yolo"):
    if fmt == "mask":
        return sorted(p for p in root.rglob("*.jpg") if not p.stem.endswith("_mask"))
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.parent.name == "images")


def class_names(root, fmt):
    if fmt == "mask":
        c = pd.read_csv(next(root.rglob("_classes.csv")), skipinitialspace=True)
        return {int(v): n.strip() for v, n in zip(c.iloc[:, 0], c.iloc[:, 1])}
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    return dict(enumerate(names if isinstance(names, list) else [names[k] for k in sorted(names)]))


def yolo_boxes(img_path, fmt):
    """-> list of (class_value, xc, yc, w, h) normalised, in the source's own class ids."""
    if fmt == "yolo":
        lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        if not lab.exists():
            return []
        return [(int(r[0]), *map(float, r[1:5])) for r in (l.split() for l in lab.read_text().splitlines())
                if len(r) >= 5]
    m = cv2.imread(str(img_path.with_name(img_path.stem + "_mask.png")), cv2.IMREAD_GRAYSCALE)
    H, W = m.shape
    out = []
    for v in np.unique(m):
        if v == 0:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((m == v).astype(np.uint8), connectivity=8)
        for x, y, w, h, area in st[1:]:
            if area >= MIN_BLOB:
                out.append((int(v), (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
    return out


# ---------- similarity ----------
def dihedral(a):
    """8 flips/90-degree turns of an HxW(xC) array."""
    r = [np.rot90(a, k) for k in range(4)]
    return r + [x[:, ::-1] for x in r]


def load_center(path, size):
    """Central 70% of the photo (drops the black corners Roboflow's rotation adds), resized square."""
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    im = im[int(.15 * h):int(.85 * h), int(.15 * w):int(.85 * w)]
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def _ph(g):
    d = cv2.dct(np.ascontiguousarray(g, dtype=np.float32))[:8, :8]
    return np.packbits((d > np.median(d)).flatten())


def phash(path):
    """(8, 8) uint8: pHash of the centre crop under each flip/90-degree turn (row 0 = as is)."""
    g = cv2.cvtColor(load_center(path, 32), cv2.COLOR_BGR2GRAY)
    return np.stack([_ph(v) for v in dihedral(g)])


def hamming(A, B):
    """A (n,8,8), B (m,8,8) -> (n,m) bit distance, minimised over the 8 variants of A."""
    out = np.empty((len(A), len(B)), np.uint8)
    for s in range(0, len(A), 128):
        d = [np.unpackbits(A[s:s + 128, f, None, :] ^ B[None, :, 0], axis=2).sum(2) for f in range(8)]
        out[s:s + 128] = np.min(d, axis=0)
    return out


@torch.no_grad()
def embed(paths):
    """DINOv2-S CLS of the centre crop: (averaged over the 8 flips/turns -> orientation-invariant, as-is view),
    both L2-normed."""
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                              img_size=224).eval().cuda()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
    out, raw = [], []
    norm = lambda t: torch.nn.functional.normalize(t, dim=1).cpu().numpy()
    for s in range(0, len(paths), 32):
        x = np.stack([load_center(p, 224)[:, :, ::-1] for p in paths[s:s + 32]])
        x = (torch.from_numpy(x.copy()).cuda().permute(0, 3, 1, 2).float() / 255 - mean) / std
        f = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(4):
                xr = torch.rot90(x, k, (2, 3))
                fk = model(xr).float()
                if k == 0:
                    raw.append(norm(fk))
                f = f + fk + model(xr.flip(3)).float()
        out.append(norm(f))
    return np.concatenate(out), np.concatenate(raw)


class Sift:
    """Cached SIFT features at 512 px; verify(a, b) = RANSAC homography inliers, best of b as-is / mirrored."""

    def __init__(self):
        self.sift, self.cache = cv2.SIFT_create(nfeatures=1500), {}
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def feats(self, path, mirror=False):
        key = (str(path), mirror)
        if key not in self.cache:
            g = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (512, 512), interpolation=cv2.INTER_AREA)
            self.cache[key] = self.sift.detectAndCompute(g[:, ::-1].copy() if mirror else g, None)
        return self.cache[key]

    def inliers(self, a, b):
        best = 0
        ka, da = self.feats(a)
        for mirror in (False, True):
            kb, db = self.feats(b, mirror)
            if da is None or db is None or len(ka) < 8 or len(kb) < 8:
                continue
            good = [m for m, n in (p for p in self.bf.knnMatch(da, db, k=2) if len(p) == 2)
                    if m.distance < 0.75 * n.distance]
            if len(good) < 8:
                continue
            src = np.float32([ka[m.queryIdx].pt for m in good])
            dst = np.float32([kb[m.trainIdx].pt for m in good])
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
            best = max(best, int(mask.sum()) if mask is not None else 0)
        return best


def calibrate(ours, ours_group, E, sift, rng):
    """Inlier threshold separating our Roboflow copies (same photo) from the hardest different photos
    (highest-cosine pairs from different source names)."""
    g = pd.Series(ours_group).astype("category").cat.codes.values
    trip = [list(v) for v in pd.Series(np.arange(len(g))).groupby(g).groups.values() if 2 <= len(v) <= 3]
    pos_pairs = [(t[0], t[1]) for t in (trip[i] for i in rng.choice(len(trip), min(150, len(trip)), False))]
    sims = E @ E.T
    np.fill_diagonal(sims, -1)
    sims[g[:, None] == g[None]] = -1
    hard = np.dstack(np.unravel_index(np.argsort(-sims, axis=None)[:4000:2], sims.shape))[0]
    neg_pairs = [tuple(p) for p in hard[rng.choice(len(hard), 300, False)]]
    pos = np.array([sift.inliers(ours[i], ours[j]) for i, j in pos_pairs])
    neg = np.array([sift.inliers(ours[i], ours[j]) for i, j in neg_pairs])
    return pos, neg, neg_pairs


def montage(pairs, out, title):
    tiles = []
    for a, b, txt in pairs[:40]:
        t = np.hstack([cv2.resize(cv2.imread(str(a)), (160, 160)), cv2.resize(cv2.imread(str(b)), (160, 160))])
        cv2.putText(t, txt, (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        return
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    grid = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
    cv2.putText(grid, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.imwrite(str(out), grid)


def main(min_inliers=50):
    # 50: our Roboflow copies have median 178 inliers (5th pct 83); unrelated photos ~9. Our "different-name" pairs
    # above ~200 are the same photo re-uploaded under another name, 60-110 are consecutive shots of one person, so
    # 50 also removes near-identical shots (strict on purpose for an external test).
    rng = np.random.RandomState(0)
    ours = list_images(DATA)
    ext = [(ds, p) for ds, (root, fmt) in DATASETS.items() if root.exists() for p in list_images(root, fmt)]
    assert ext, "no external images found"
    ext_ds, ext_p = [d for d, _ in ext], [p for _, p in ext]
    print(f"ours {len(ours)} images; external {len(ext_p)} images", flush=True)

    ours_src = [source_group(p.name) for p in ours]
    ext_src = [source_group(p.name) for p in ext_p]
    H_o, H_e = np.stack([phash(p) for p in ours]), np.stack([phash(p) for p in ext_p])
    (E_o, R_o), (E_e, R_e) = embed(ours), embed(ext_p)
    upright = R_o.mean(0) / np.linalg.norm(R_o.mean(0))  # our photos are upright faces
    sift = Sift()
    pos, neg, neg_pairs = calibrate(ours, ours_src, E_o, sift, rng)
    calib = (f"SIFT+RANSAC inliers: our known copies median {np.median(pos):.0f} (5th pct {np.percentile(pos, 5):.0f}); "
             f"hardest different photos median {np.median(neg):.0f} (99.5th pct {np.percentile(neg, 99.5):.0f}, "
             f"max {neg.max()})\n-> duplicate if >= {min_inliers} inliers: catches "
             f"{(pos >= min_inliers).mean() * 100:.1f}% of known copies, "
             f"{(neg >= min_inliers).mean() * 100:.1f}% of hardest different-photo pairs")
    print(calib, flush=True)
    montage([(ours[i], ours[j], f"{n} inl") for (i, j), n in sorted(zip(neg_pairs, neg), key=lambda t: -t[1])],
            COH / "review_calibration_hard_negatives.jpg", "calibration: hardest DIFFERENT-name pairs in our data")

    # 1) external vs ours: candidates -> geometric verification
    ham = hamming(H_e, H_o)
    cos = E_e @ E_o.T
    by_name = pd.Series(range(len(ours)), index=ours_src).groupby(level=0).apply(list).to_dict()
    rows, removed_pairs, border_pairs = [], [], []
    for k, p in enumerate(ext_p):
        cand = set(by_name.get(ext_src[k], [])) | {int(ham[k].argmin())}
        cand |= {int(j) for j in np.argsort(-cos[k])[:TOPK] if cos[k, j] >= COS_MIN}
        scored = sorted(((sift.inliers(p, ours[j]), j) for j in cand), reverse=True)
        n_inl, j = scored[0]
        dup = n_inl >= min_inliers
        rows.append({"dataset": ext_ds[k], "file": str(p), "source_name": ext_src[k], "nearest_ours": ours[j].name,
                     "inliers": n_inl, "phash_bits": int(ham[k, j]), "cosine": round(float(cos[k, j]), 4),
                     "same_name": ext_src[k] in by_name, "dup_of_ours": dup,
                     # ACNE04 file names ('levle<grade>_<n>'): a different shot, but the same clinical source (and
                     # possibly patients) as ACNE04 photos inside our data -> report results with and without these
                     "acne04_source": ext_src[k].startswith("levle")})
        (removed_pairs if dup else border_pairs).append((p, ours[j], f"{n_inl} inl cos {cos[k, j]:.3f}", n_inl))
        if k % 200 == 0:
            print(f"  verified {k}/{len(ext_p)}", flush=True)
    rep = pd.DataFrame(rows)

    # 2) copies inside the external pool: Roboflow source name, or verified among DINOv2 neighbours
    n = len(ext_p)
    ce = E_e @ E_e.T
    np.fill_diagonal(ce, -1)
    src_codes = pd.Series([f"{d}|{s}" for d, s in zip(ext_ds, ext_src)]).astype("category").cat.codes.values
    edges = set()
    for c in np.unique(src_codes):
        idx = np.flatnonzero(src_codes == c)
        edges |= {(int(idx[0]), int(j)) for j in idx[1:]}
    for i in range(n):
        for j in np.argsort(-ce[i])[:TOPK]:
            if ce[i, j] >= COS_MIN and (min(i, j), max(i, j)) not in edges and \
                    sift.inliers(ext_p[i], ext_p[j]) >= min_inliers:
                edges.add((min(i, j), max(i, j)))
    ii, jj = (np.array(x) for x in zip(*edges)) if edges else (np.array([], int), np.array([], int))
    _, cluster = connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)), directed=False)
    rep["ext_cluster"] = cluster
    rep["cluster_size"] = rep.groupby("ext_cluster").file.transform("size")
    rep["cluster_has_ours"] = rep.ext_cluster.isin(set(rep.loc[rep.dup_of_ours, "ext_cluster"]))
    rep["upright_score"] = (R_e @ upright).round(4)  # picks the un-rotated copy of a turned/flipped set
    best = rep.sort_values(["upright_score", "file"], ascending=[False, True]).drop_duplicates("ext_cluster").index
    rep["keep"] = ~rep.cluster_has_ours & rep.index.isin(best)

    # 3) labels (source classes) and the duplicate-free copy in external/data
    names = {ds: class_names(root, fmt) for ds, (root, fmt) in DATASETS.items() if root.exists()}
    fmts = {ds: fmt for ds, (_, fmt) in DATASETS.items()}
    ids = {ds: sorted(c for c in names[ds] if not (fmts[ds] == "mask" and c == 0)) for ds in names}
    box_lists = [yolo_boxes(p, fmts[d]) for d, p in zip(ext_ds, ext_p)]
    rep["n_boxes"] = [len(b) for b in box_lists]
    rep["labels"] = [";".join(names[d][b[0]] for b in bl) for d, bl in zip(ext_ds, box_lists)]
    for ds in names:
        if (OUTD / ds).exists():
            shutil.rmtree(OUTD / ds)
        (OUTD / ds / "images").mkdir(parents=True)
        (OUTD / ds / "labels").mkdir(parents=True)
        yaml.safe_dump({"path": str(OUTD / ds), "train": "images", "val": "images", "nc": len(ids[ds]),
                        "names": [names[ds][c] for c in ids[ds]], "source": str(DATASETS[ds][0]),
                        "note": "duplicate-free external cohort (code/rerun/s17_external_dedup.py)"},
                       open(OUTD / ds / "data.yaml", "w"), sort_keys=False)
    for k in np.flatnonzero(rep.keep.values):
        ds, p = ext_ds[k], ext_p[k]
        remap = {c: i for i, c in enumerate(ids[ds])}
        shutil.copy2(p, OUTD / ds / "images" / p.name)
        (OUTD / ds / "labels" / (p.stem + ".txt")).write_text(
            "".join(f"{remap[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in box_lists[k]))

    COH.mkdir(parents=True, exist_ok=True)
    rep.to_csv(COH / "dedup_report.csv", index=False)
    rep[rep.keep].to_csv(COH / "kept_images.csv", index=False)
    montage([t[:3] for t in sorted(removed_pairs, key=lambda t: t[3])], COH / "review_removed.jpg",
            "REMOVED (weakest matches first): external (left) vs ours (right)")
    montage([t[:3] for t in sorted(border_pairs, key=lambda t: -t[3])], COH / "review_borderline.jpg",
            "KEPT (strongest matches first): check these are different photos")

    lines = [calib, ""]
    for ds, g in rep.groupby("dataset"):
        lab_all = pd.Series([l for s in g.labels for l in s.split(";") if l]).value_counts()
        lab_kept = pd.Series([l for s in g[g.keep].labels for l in s.split(";") if l]).value_counts()
        lines += [f"== {ds}: classes {[names[ds][c] for c in ids[ds]]}",
                  f"   images {len(g)} = {g.ext_cluster.nunique()} distinct photos | images that copy one of ours "
                  f"{g.dup_of_ours.sum()} (same name {(g.same_name & g.dup_of_ours).sum()}) | photos removed "
                  f"{g[g.cluster_has_ours].ext_cluster.nunique()} | kept photos {g.keep.sum()} "
                  f"(largest copy cluster {g.cluster_size.max()})",
                  "   boxes per class (all images -> kept photos):",
                  *[f"     {c:20s} {lab_all.get(c, 0):6d} -> {lab_kept.get(c, 0):6d}" for c in lab_all.index], ""]
    lines.append(f"TOTAL kept duplicate-free external photos: {rep.keep.sum()} of {len(rep)} images -> {OUTD}")
    (COH / "dedup_summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
