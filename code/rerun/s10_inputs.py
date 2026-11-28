"""Step 10 (Phase 1.1-1.6): new tabular features and image-channel caches, same row order as features.csv.

Feature groups (outputs/features_v2.csv, group lists in outputs/features_v2_groups.json):
  gwo       the 7 GWO-PSO features (copied)
  geom      box w, h, log area, aspect, centre x/y (photo-normalised)
  shape     SAM mask: fill of box, eccentricity, solidity, compactness, SAM IoU, fallback flag
  contrast  lesion (mask) minus surrounding skin ring: dL*, da*, db*, dE, d erythema idx, d melanin idx, dITA,
            plus lesion L*/a* std
  sog       the same lesion/ring colour stats after Shades-of-Gray (p=6) colour constancy per photo
  photoctx  context arm only: ROIs in photo, size rank in photo, log(area / photo median area)
Image caches (outputs/cache/*.npy, uint8 memmaps, N x 224 x 224 x C):
  mask_t13     SAM mask in the tight 1.3x window (aligned with crops224_ctx.npy)
  clues_t13    erythema-index, melanin-index and Laplacian-magnitude maps in the same window
  sog_t13      Shades-of-Gray colour-normalised RGB crop, same window
  ctx25 / mask_ctx25   wider crop: side >= max(2.5 x box, 64 px), and its mask
"""
import json
import pickle

import cv2
import numpy as np
import pandas as pd
from skimage.measure import regionprops

from common import OUT
from s09_masks import load_mask

CACHE = OUT / "cache"
CACHE.mkdir(exist_ok=True)
S = 224


def win13(r, h, w):  # identical to s06_tweaks.load_context_crops
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    hw, hh = (r.x2 - r.x1 + 1) * 1.3 / 2, (r.y2 - r.y1 + 1) * 1.3 / 2
    return (max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(w, int(round(cx + hw))), min(h, int(round(cy + hh))))


def win25(r, h, w):
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    side = max(2.5 * max(r.x2 - r.x1 + 1, r.y2 - r.y1 + 1), 64)
    return (max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2))),
            min(w, int(round(cx + side / 2))), min(h, int(round(cy + side / 2))))


def mask_in(entry, win):
    """ROI mask (stored in its 3x window) pasted into another window."""
    mx1, my1, m = load_mask(entry)
    x1, y1, x2, y2 = win
    out = np.zeros((y2 - y1, x2 - x1), bool)
    ox1, oy1 = max(x1, mx1), max(y1, my1)
    ox2, oy2 = min(x2, mx1 + m.shape[1]), min(y2, my1 + m.shape[0])
    if ox2 > ox1 and oy2 > oy1:
        out[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1] = m[oy1 - my1:oy2 - my1, ox1 - mx1:ox2 - mx1]
    return out


def shades_of_gray(img, p=6):
    f = img.astype(np.float32) + 1
    illum = np.power(np.mean(np.power(f, p), axis=(0, 1)), 1 / p)
    return np.clip(f * (illum.mean() / illum), 0, 255).astype(np.uint8)


def indices(rgb):
    """Erythema and melanin indices (Diffey-style, log10 reflectance) per pixel."""
    f = rgb.astype(np.float32) / 255 + 1e-3
    ei = 100 * (np.log10(f[..., 0]) - np.log10(f[..., 1]))
    mi = 100 * np.log10(1 / f[..., 0])
    return ei, mi


def colour_stats(rgb, lesion, ring):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    ei, mi = indices(rgb)
    if lesion.sum() == 0 or ring.sum() == 0:
        return None
    d = {}
    for k, ch in {"L": L, "a": a, "b": b, "ei": ei, "mi": mi}.items():
        d[k] = ch[lesion].mean() - ch[ring].mean()
    ita = lambda m: np.degrees(np.arctan2(L[m].mean() - 50, b[m].mean()))
    d["dE"] = np.sqrt(d["L"] ** 2 + d["a"] ** 2 + d["b"] ** 2)
    d["ita"] = ita(lesion) - ita(ring)
    d["Lstd"], d["astd"] = L[lesion].std(), a[lesion].std()
    return d


def main():
    df = pd.read_csv(OUT / "features.csv")
    masks = pickle.load(open(OUT / "masks.pkl", "rb"))
    mmeta = pd.read_csv(OUT / "masks_meta.csv").set_index("row").loc[np.arange(len(df))]
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    N = len(df)
    mm = lambda name, c: np.lib.format.open_memmap(CACHE / f"{name}.npy", "w+", np.uint8, (N, S, S, c))
    c_mask, c_clue, c_sog = mm("mask_t13", 1), mm("clues_t13", 3), mm("sog_t13", 3)
    c_ctx, c_mctx = mm("ctx25", 3), mm("mask_ctx25", 1)
    rows = [None] * N
    for n, (path, grp) in enumerate(df.groupby("image_path", sort=False)):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        sog = shades_of_gray(img)
        ei, mi = indices(img)
        lap = np.abs(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3))
        clue = np.stack([np.clip((ei + 10) * 6, 0, 255), np.clip(mi * 2.5, 0, 255), np.clip(lap * 4, 0, 255)],
                        -1).astype(np.uint8)
        areas = (grp.x2 - grp.x1 + 1) * (grp.y2 - grp.y1 + 1)
        for r in grp.itertuples():
            i = r.Index
            x1, y1, x2, y2 = win13(r, h, w)
            m13 = mask_in(masks[i], (x1, y1, x2, y2))
            rs = lambda a, interp=cv2.INTER_LINEAR: cv2.resize(a, (S, S), interpolation=interp)
            c_mask[i, ..., 0] = rs(m13.astype(np.uint8) * 255, cv2.INTER_NEAREST)
            c_clue[i] = rs(clue[y1:y2, x1:x2])
            c_sog[i] = rs(sog[y1:y2, x1:x2])
            wx = win25(r, h, w)
            c_ctx[i] = rs(img[wx[1]:wx[3], wx[0]:wx[2]])
            c_mctx[i, ..., 0] = rs(mask_in(masks[i], wx).astype(np.uint8) * 255, cv2.INTER_NEAREST)

            # lesion = mask; ring = 2x box band minus the dilated mask (skin around the lesion)
            rw = (max(0, r.x1 - (r.x2 - r.x1 + 1)), max(0, r.y1 - (r.y2 - r.y1 + 1)),
                  min(w, r.x2 + (r.x2 - r.x1 + 2)), min(h, r.y2 + (r.y2 - r.y1 + 2)))
            les = mask_in(masks[i], rw)
            ring = ~cv2.dilate(les.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            crop, scrop = img[rw[1]:rw[3], rw[0]:rw[2]], sog[rw[1]:rw[3], rw[0]:rw[2]]
            rec = {"box_w": r.x2 - r.x1 + 1, "box_h": r.y2 - r.y1 + 1,
                   "box_logarea": np.log((r.x2 - r.x1 + 1) * (r.y2 - r.y1 + 1)),
                   "box_aspect": (r.x2 - r.x1 + 1) / (r.y2 - r.y1 + 1),
                   "box_cx": (r.x1 + r.x2) / 2 / w, "box_cy": (r.y1 + r.y2) / 2 / h,
                   "ctx_n_rois": len(grp), "ctx_size_rank": (areas < areas[i]).mean(),
                   "ctx_logarea_rel": np.log(areas[i] / np.median(areas)),
                   "shape_fill": mmeta.at[i, "fill"], "shape_sam_iou": mmeta.at[i, "sam_iou"],
                   "shape_fallback": float(mmeta.at[i, "fallback"])}
            props = regionprops(les.astype(np.uint8))
            if props:
                p = props[0]
                rec.update(shape_ecc=p.eccentricity, shape_solidity=p.solidity,
                           shape_compact=p.perimeter ** 2 / max(p.area, 1) / (4 * np.pi))
            for prefix, src in (("con", crop), ("sog", scrop)):
                st = colour_stats(src, les, ring)
                if st:
                    rec.update({f"{prefix}_{k}": v for k, v in st.items()})
            rows[i] = rec
        if n % 300 == 0:
            print(f"{n} photos", flush=True)
    for a in (c_mask, c_clue, c_sog, c_ctx, c_mctx):
        a.flush()
    F = pd.DataFrame(rows)
    F = F.fillna(F.median(numeric_only=True))
    for c in sel:
        F[c] = df[c].values
    F.to_csv(OUT / "features_v2.csv", index=False)
    groups = {"gwo": sel, "geom": [c for c in F if c.startswith("box_")],
              "shape": [c for c in F if c.startswith("shape_")],
              "contrast": [c for c in F if c.startswith("con_")], "sog": [c for c in F if c.startswith("sog_")],
              "photoctx": [c for c in F if c.startswith("ctx_")]}
    json.dump(groups, open(OUT / "features_v2_groups.json", "w"), indent=2)
    const = [c for c in F if F[c].std() == 0]
    print("features_v2:", F.shape, "| NaN", int(F.isna().sum().sum()), "| constant", const)
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
