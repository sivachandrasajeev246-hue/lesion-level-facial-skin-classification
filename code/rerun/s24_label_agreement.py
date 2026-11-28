"""Step 24: label agreement between our dataset and the external Facial Skin cohort on the SAME photos.

The 243 Facial Skin images that s17 removed as copies of our photos carry both datasets' boxes. Each external
image is registered to its matched copy of ours (SIFT + RANSAC homography, as-is or mirrored), its boxes are mapped
into our image, and boxes are paired by IoU (greedy, >= 0.3). Result: a confusion table external class x our class,
plus boxes that only one dataset drew. Answers whether the external drop is the model or a different labelling.

  python s24_label_agreement.py  -> outputs/diagnose/label_agreement/{pairs.csv, confusion.csv, summary.txt}
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import CLASSES, OUT
from s17_external_dedup import DATASETS, EXT, class_names, yolo_boxes

DST = OUT / "diagnose" / "label_agreement"
DST.mkdir(parents=True, exist_ok=True)
IOU_MIN = 0.3
SIFT = cv2.SIFT_create(nfeatures=4000)
BF = cv2.BFMatcher(cv2.NORM_L2)


def homography(ext_img, our_img):
    """-> (H mapping external pixels into our pixels, inliers), trying our image as-is and mirrored."""
    ka, da = SIFT.detectAndCompute(cv2.cvtColor(ext_img, cv2.COLOR_BGR2GRAY), None)
    best = (None, 0)
    w = our_img.shape[1]
    for mirror in (False, True):
        g = cv2.cvtColor(our_img[:, ::-1] if mirror else our_img, cv2.COLOR_BGR2GRAY)
        kb, db = SIFT.detectAndCompute(np.ascontiguousarray(g), None)
        if da is None or db is None:
            continue
        good = [m for m, n in (p for p in BF.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            continue
        H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),
                                     np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 4.0)
        if H is not None and mask.sum() > best[1]:
            if mirror:  # undo the mirror: x -> w - 1 - x
                H = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], float) @ H
            best = (H, int(mask.sum()))
    return best


def warp_box(H, b):
    x1, y1, x2, y2 = b
    pts = cv2.perspectiveTransform(np.float32([[[x1, y1]], [[x2, y1]], [[x1, y2]], [[x2, y2]]]), H)[:, 0]
    return [*pts.min(0), *pts.max(0)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    rep = pd.read_csv(EXT / "cohort" / "dedup_report.csv")
    rep = rep[(rep.dataset == "facial_skin_ycphacks") & rep.dup_of_ours.astype(str).eq("True")]
    root, fmt = DATASETS["facial_skin_ycphacks"]
    names = class_names(root, fmt)
    lmap = json.load(open(EXT / "cohort" / "label_map.json"))
    df = pd.read_csv(OUT / "features.csv")
    df["base"] = df.image_path.map(lambda p: Path(p).name)
    by_base = {b: g for b, g in df.groupby("base")}
    rows, skipped = [], []
    for r in rep.itertuples():
        ours = by_base.get(r.nearest_ours)
        if ours is None:
            skipped.append((r.file, "our image not in features.csv"))
            continue
        ext_img, our_img = cv2.imread(r.file), cv2.imread(ours.image_path.iloc[0])
        H, n_in = homography(ext_img, our_img)
        if H is None or n_in < 30:
            skipped.append((r.file, f"registration failed ({n_in} inliers)"))
            continue
        h, w = ext_img.shape[:2]
        ext = [(names[c], warp_box(H, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
               for c, xc, yc, bw, bh in yolo_boxes(Path(r.file), fmt)]
        our = [(CLASSES[int(c)], [x1, y1, x2, y2]) for c, x1, y1, x2, y2 in ours[["class", "x1", "y1", "x2", "y2"]].values]
        cand = sorted(((iou(eb, ob), i, j) for i, (_, eb) in enumerate(ext) for j, (_, ob) in enumerate(our)),
                      reverse=True)
        used_e, used_o = set(), set()
        for v, i, j in cand:
            if v < IOU_MIN:
                break
            if i in used_e or j in used_o:
                continue
            used_e.add(i), used_o.add(j)
            rows.append({"photo": r.source_name, "inliers": n_in, "ext_class": ext[i][0], "our_class": our[j][0],
                         "iou": round(v, 3)})
        rows += [{"photo": r.source_name, "inliers": n_in, "ext_class": c, "our_class": "(none)", "iou": 0}
                 for i, (c, _) in enumerate(ext) if i not in used_e]
        rows += [{"photo": r.source_name, "inliers": n_in, "ext_class": "(none)", "our_class": c, "iou": 0}
                 for j, (c, _) in enumerate(our) if j not in used_o]
    P = pd.DataFrame(rows)
    P.to_csv(DST / "pairs.csv", index=False)
    conf = pd.crosstab(P.ext_class, P.our_class, margins=True)
    conf.to_csv(DST / "confusion.csv")
    m = P[(P.ext_class != "(none)") & (P.our_class != "(none)")]
    m = m.assign(ext_mapped=m.ext_class.map({**lmap["map"]}).fillna("(" + m.ext_class + ")"))
    agree = (m.ext_mapped == m.our_class)
    mapped = m[~m.ext_mapped.str.startswith("(")]
    with open(DST / "summary.txt", "w") as f:
        f.write(f"photos registered: {P.photo.nunique()} of {len(rep)}; skipped {len(skipped)}\n")
        for s in skipped:
            f.write(f"  skipped: {s}\n")
        f.write(f"boxes: external {int((P.ext_class != '(none)').sum())}, ours {int((P.our_class != '(none)').sum())}, "
                f"paired (IoU >= {IOU_MIN}) {len(m)}\n")
        f.write(f"paired boxes whose external class maps to one of ours: {len(mapped)}; same class after mapping: "
                f"{(mapped.ext_mapped == mapped.our_class).mean():.3f}\n\n")
        f.write("per our class: share of paired boxes the external set gives the same (mapped) class\n")
        for c in CLASSES:
            mc = m[m.our_class == c]
            if len(mc):
                f.write(f"  {c:12s} n={len(mc):4d} same={agree[mc.index].mean():.3f}  external labels: "
                        f"{mc.ext_class.value_counts().to_dict()}\n")
        f.write("\nconfusion (rows external class, cols our class):\n" + conf.to_string() + "\n")
    print(open(DST / "summary.txt").read())


if __name__ == "__main__":
    main()
