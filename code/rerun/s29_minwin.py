"""Step 29 (fix test B3, tiny lesions): crop caches with a minimum window, so a ~20 px lesion keeps some
surrounding skin instead of being blown up from its own pixels to 224.

  tight13_min48: s10 win13 (1.3x box), each side at least 48 px
  ctx25_min128:  s10 win25 (2.5x longest side), at least 128 px (s10 uses 64)

  python s29_minwin.py -> outputs/cache/{tight13_min48,ctx25_min128}.npy  (row-aligned with features.csv)
"""
import cv2
import numpy as np
import pandas as pd

from common import OUT
from s10_inputs import CACHE, S

MIN13, MIN25 = 48, 128


def window(cx, cy, sw, sh, h, w):
    return (max(0, int(round(cx - sw / 2))), max(0, int(round(cy - sh / 2))),
            min(w, int(round(cx + sw / 2))), min(h, int(round(cy + sh / 2))))


def main():
    df = pd.read_csv(OUT / "features.csv")
    mm = lambda name: np.lib.format.open_memmap(CACHE / f"{name}.npy", "w+", np.uint8, (len(df), S, S, 3))
    c13, c25 = mm(f"tight13_min{MIN13}"), mm(f"ctx25_min{MIN25}")
    for n, (p, g) in enumerate(df.groupby("image_path", sort=False)):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for r in g.itertuples():
            cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            bw, bh = r.x2 - r.x1 + 1, r.y2 - r.y1 + 1
            side = max(2.5 * max(bw, bh), MIN25)
            for arr, (x1, y1, x2, y2) in ((c13, window(cx, cy, max(1.3 * bw, MIN13), max(1.3 * bh, MIN13), h, w)),
                                          (c25, window(cx, cy, side, side, h, w))):
                arr[r.Index] = cv2.resize(img[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LINEAR)
        if n % 500 == 0:
            print(f"{n} photos", flush=True)
    c13.flush(), c25.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
