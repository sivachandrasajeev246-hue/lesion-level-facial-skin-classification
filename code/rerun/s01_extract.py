"""Step 1: ROI extraction, real RGB/CIELAB/GLCM handcrafted features, skin-tone (ITA), grouped folds.

Faithful to manuscript §3.2-3.3: YOLO boxes -> pixel ROIs -> 128x128 -> RGB + CIELAB moments + GLCM
(contrast, homogeneity, energy, correlation, entropy). Uses scikit-image / OpenCV (no fallbacks).
"""
import numpy as np
import pandas as pd
import cv2
from joblib import Parallel, delayed
from scipy import stats
from skimage.color import rgb2lab
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA, OUT, IMG_EXTS, source_group

RESIZE = (128, 128)
DISTANCES = [1, 2, 4]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def read_boxes(img_path, w, h):
    parts = list(img_path.parts)
    parts[parts.index("images")] = "labels"
    lbl = type(img_path)(*parts).with_suffix(".txt")
    boxes = []
    if not lbl.exists():
        return boxes
    for line in open(lbl):
        p = line.strip().split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        xc, yc, bw, bh = map(float, p[1:5])
        x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
        x2, y2 = min(w - 1, int((xc + bw / 2) * w)), min(h - 1, int((yc + bh / 2) * h))
        if x2 > x1 and y2 > y1:
            boxes.append((c, x1, y1, x2, y2))
    return boxes


def moments(prefix, arr):
    arr = arr.ravel().astype(np.float64)
    return {f"{prefix}_mean": arr.mean(), f"{prefix}_std": arr.std(),
            f"{prefix}_skew": float(stats.skew(arr)), f"{prefix}_kurtosis": float(stats.kurtosis(arr))}


def handcrafted(roi):
    small = cv2.resize(roi, RESIZE, interpolation=cv2.INTER_AREA)
    f = {}
    for i, ch in enumerate("RGB"):
        f.update(moments(ch, small[..., i]))
    lab = rgb2lab(small)
    for i, ch in enumerate(["L", "a", "b"]):
        f.update(moments(ch, lab[..., i]))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray, distances=DISTANCES, angles=ANGLES, levels=256, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        v = graycoprops(glcm, prop)
        f[f"glcm_{prop}_mean"], f[f"glcm_{prop}_std"] = float(np.nanmean(v)), float(np.nanstd(v))
    ent = [-np.sum(p[p > 0] * np.log2(p[p > 0])) for p in
           (glcm[:, :, d, a] for d in range(len(DISTANCES)) for a in range(len(ANGLES)))]
    f["glcm_entropy"] = float(np.mean(ent))
    return f


def ita(img, x1, y1, x2, y2):
    """Individual Typology Angle of the skin ring surrounding the lesion (falls back to the ROI itself)."""
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - bw // 2), max(0, y1 - bh // 2)
    X2, Y2 = min(w - 1, x2 + bw // 2), min(h - 1, y2 + bh // 2)
    patch = img[Y1:Y2 + 1, X1:X2 + 1]
    mask = np.ones(patch.shape[:2], bool)
    mask[y1 - Y1:y2 - Y1 + 1, x1 - X1:x2 - X1 + 1] = False
    if mask.sum() < 50:
        patch, mask = img[y1:y2 + 1, x1:x2 + 1], None
    lab = rgb2lab(patch)
    L, b = (lab[..., 0], lab[..., 2]) if mask is None else (lab[..., 0][mask], lab[..., 2][mask])
    return float(np.degrees(np.arctan2(np.median(L) - 50, np.median(b))))


def process(img_path):
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    rows = []
    for c, x1, y1, x2, y2 in read_boxes(img_path, w, h):
        rec = {"image_path": str(img_path), "split_rf": img_path.parent.parent.name,
               "group": source_group(img_path.name), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
               "class": c, "roi_w": x2 - x1, "roi_h": y2 - y1, "ita": ita(img, x1, y1, x2, y2)}
        rec.update(handcrafted(img[y1:y2 + 1, x1:x2 + 1]))
        rows.append(rec)
    return rows


def main():
    imgs = sorted(p for p in DATA.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print("images:", len(imgs))
    rows = [r for rs in Parallel(n_jobs=-1, verbose=1)(delayed(process)(p) for p in imgs) for r in rs]
    df = pd.DataFrame(rows)
    feat_cols = [c for c in df.columns if c.startswith(("R_", "G_", "B_", "L_", "a_", "b_", "glcm_"))]
    df[feat_cols] = df[feat_cols].fillna(0.0)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    df["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(df, df["class"], groups=df["group"])):
        df.loc[df.index[te], "fold"] = k

    df.to_csv(OUT / "features.csv", index=False)
    print("labelled ROIs:", len(df), "| features:", len(feat_cols))
    print(df["class"].value_counts().sort_index().to_string())
    te = df["fold"] == 0
    print(f"holdout: train {int((~te).sum())} / test {int(te.sum())} ({te.mean():.1%})")
    shared = set(df.loc[te, "group"]) & set(df.loc[~te, "group"])
    print("source groups shared between train and test:", len(shared))
    print("test class counts:", df.loc[te, "class"].value_counts().sort_index().tolist())
    print("constant features:", [c for c in feat_cols if df[c].std() < 1e-9])


if __name__ == "__main__":
    main()
