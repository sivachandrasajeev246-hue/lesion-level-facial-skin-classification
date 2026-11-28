"""Step 21: colour-variation fixes, screened in CV (folds 1-4 of split_v2; fold 0 never used).

Fix 1 - skin-referenced colour normalisation (per photo, needs nothing but the photo and its boxes, so it also
works at deployment): skin pixels (YCrCb skin range, outside every lesion box, not clipped) give the photo's median
skin colour; gains map it towards a fixed reference skin colour (median over training photos). The exposure (mean gain) is fully corrected (0.6-1.7); the white balance only within +-15% per channel,
so true skin redness / tone is not erased (a full per-channel match over-corrected 12% of photos). Removes Roboflow's
+-15% brightness copies and most camera white balance, keeps lesion-vs-skin contrast.
Fix 2 - brightness / white-balance / gamma augmentation during training (trainutil.colour_jitter; s12 config
"caug").

  python s21_colour.py cache    -> outputs/cache/{tight13_skn,ctx25_skn}.npy, outputs/colour_norm.csv
  python s21_colour.py report   -> outputs/results/screen_colour.csv (+ printed table) from the s12 CV runs
"""
import sys

import cv2
import numpy as np
import pandas as pd

from ckpt import CKPT
from common import CLASSES, OUT, apply_split
from s04_models import RES, metrics
from s10_inputs import CACHE, S, win13, win25

GAIN, WB = (0.6, 1.7), (0.85, 1.15)  # exposure gain, per-channel white-balance gain
CONFIGS = {"c0_v2_base": "baseline (p2b_mnv2_dual on split v2)", "c1_skn": "+ skin colour normalisation",
           "c2_caug": "+ colour augmentation", "c3_skn_caug": "+ both"}


def split_v2(df):
    return apply_split(df, "v2")


def skin_median(img, boxes):
    """Median RGB of skin pixels outside the lesion boxes; None if < 2% of the photo is skin."""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    m = cv2.inRange(ycc, (40, 133, 77), (250, 173, 127)) > 0
    m &= img.max(-1) < 250
    for x1, y1, x2, y2 in boxes:
        m[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = False
    if m.mean() < 0.02:
        return None
    return np.median(img[m], axis=0).astype(np.float32)


def cache():
    df = split_v2(pd.read_csv(OUT / "features.csv"))
    photos = df.groupby("image_path", sort=False)
    med = {p: skin_median(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), g[["x1", "y1", "x2", "y2"]].values)
           for p, g in photos}
    train_photos = df.loc[df.fold != 0, "image_path"].unique()
    ref = np.median(np.stack([med[p] for p in train_photos if med[p] is not None]), axis=0)
    N = len(df)
    mm = lambda name: np.lib.format.open_memmap(CACHE / f"{name}.npy", "w+", np.uint8, (N, S, S, 3))
    c13, c25 = mm("tight13_skn"), mm("ctx25_skn")
    rows = []
    for n, (p, g) in enumerate(photos):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if med[p] is None:
            gain = np.ones(3, np.float32)
        else:  # full exposure correction, white balance only within +-15% (keeps real redness / skin tone)
            m = np.maximum(med[p], 1)
            gain = np.clip(ref.mean() / m.mean(), *GAIN) * np.clip((ref / ref.mean()) / (m / m.mean()), *WB)
        out = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        for r in g.itertuples():
            for arr, win in ((c13, win13), (c25, win25)):
                x1, y1, x2, y2 = win(r, h, w)
                arr[r.Index] = cv2.resize(out[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LINEAR)
        rows.append({"image_path": p, "skin_found": med[p] is not None, "gain_r": gain[0], "gain_g": gain[1],
                     "gain_b": gain[2]})
        if n % 500 == 0:
            print(f"{n} photos", flush=True)
    c13.flush(), c25.flush()
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "colour_norm.csv", index=False)
    print(f"reference skin RGB {ref.round(1)} | skin found in {g.skin_found.mean() * 100:.1f}% of photos | "
          f"gain R/G/B median {g[['gain_r', 'gain_g', 'gain_b']].median().round(3).tolist()}, "
          f"min/max {g[['gain_r', 'gain_g', 'gain_b']].values.min():.2f}/{g[['gain_r', 'gain_g', 'gain_b']].values.max():.2f}")


def photo_brightness(df):
    L = {}
    for p in df.image_path.unique():
        L[p] = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2LAB)[..., 0].mean() * 100 / 255
    return df.image_path.map(L).values


def report():
    df = split_v2(pd.read_csv(OUT / "features.csv"))
    y = df["class"].values
    L = photo_brightness(df)
    rows = []
    for name, desc in CONFIGS.items():
        hits = sorted((CKPT / "p2").glob(f"{name}__*"))
        if not hits:
            continue
        probs = np.full((len(df), len(CLASSES)), np.nan)
        for f in (1, 2, 3, 4):
            z = hits[0] / f"cv_{f}" / "seed_42" / "preds_eval.npz"
            if z.exists():
                z = np.load(z)
                probs[z["eval_idx"]] = z["eval_probs"]
        done = ~np.isnan(probs[:, 0])
        if not done.any():
            continue
        pred = probs.argmax(1)
        m = metrics(y[done], pred[done])
        ok = pred == y
        q = pd.qcut(L[done], 4, labels=False)
        acc_q = [ok[done][q == k].mean() for k in range(4)]
        dk = done & (y == CLASSES.index("darkspot"))
        rows.append({"config": name, "change": desc, "folds": int(len({int(v) for v in df.fold[done]})),
                     "acc": m["accuracy"], "mF1": m["macro_f1"], **{f"f1_{c}": m[f"f1_{c}"] for c in CLASSES},
                     "acc_darkest_q": acc_q[0], "acc_brightest_q": acc_q[3],
                     "bright_gap": max(acc_q) - min(acc_q), "darkspot_recall": ok[dk].mean()})
    res = pd.DataFrame(rows).round(4)
    res.to_csv(RES / "screen_colour.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.to_string(index=False))


if __name__ == "__main__":
    {"cache": cache, "report": report}[sys.argv[1]]()
