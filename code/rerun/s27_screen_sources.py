"""Step 27: CV screen of multi-source training (s25 sources, one head each) against the same recipe on our data
only (c2_caug = p2b_mnv2_dual + split v2 + colour aug). Folds 1-4 of split v2, seed 42; test fold 0 never used.

  python s27_screen_sources.py -> outputs/results/screen_sources.csv (+ printed table, photo-bootstrap deltas)
  python s27_screen_sources.py fixes fx_nophone fx_minwin ...  -> outputs/results/screen_fixes.csv (s28 fix screen)
Columns also give the folds where the config beats the reference and accuracy on the phone session, the ACNE04
photos and lesions < 24 px (the problems the fixes target).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ckpt import CKPT
from common import CLASSES, OUT, apply_split
from s04_models import RES, metrics

REF = "c2_caug"
CONFIGS = {"c2_caug": "our data only (reference)", "ms1_fs": "+ Facial Skin (train half)",
           "ms2_fs_bm_tn": "+ Facial Skin, Barely mirror, Tan nhang", "ms3_all": "+ all four (incl. East West)"}


def oof(name, n):
    hits = sorted((CKPT / "p2").glob(f"{name}__*"))
    p = np.full(n, -1)
    for f in (1, 2, 3, 4):
        z = hits[0] / f"cv_{f}" / "seed_42" / "preds_eval.npz" if hits else None
        if z is None or not z.exists():
            return None
        z = np.load(z)
        p[z["eval_idx"]] = z["eval_probs"].argmax(1)
    return p


def main(out_name="screen_sources", configs=None):
    configs = {REF: CONFIGS[REF], **{k: CONFIGS.get(k, k) for k in configs}} if configs else CONFIGS
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y = df["class"].values
    P = {k: p for k in configs if (p := oof(k, len(df))) is not None}
    done = P[REF] >= 0
    groups = df.group.values[done]
    ug = np.unique(groups)
    by_g = [np.flatnonzero(groups == g) for g in ug]
    rng = np.random.RandomState(0)
    boots = [np.concatenate([by_g[i] for i in rng.randint(0, len(ug), len(ug))]) for _ in range(1000)]
    mf = lambda yy, pp: f1_score(yy, pp, average="macro", labels=range(len(CLASSES)))
    yd = y[done]
    fold = df.fold.values[done]
    sub = {"acc_phone": df.group.str.startswith("photo_2024").values[done],
           "acc_acne04": df.group.str.startswith("levle").values[done],
           "acc_lt24px": (np.maximum(df.roi_w, df.roi_h) < 24).values[done]}
    rows = []
    for k, p in P.items():
        pk, pr = p[done], P[REF][done]
        m = metrics(yd, pk)
        d = [mf(yd[s], pk[s]) - mf(yd[s], pr[s]) for s in boots]
        rows.append({"config": k, "change": configs[k], "acc": m["accuracy"], "mF1": m["macro_f1"],
                     **{f"f1_{c}": m[f"f1_{c}"] for c in CLASSES},
                     **{n: (pk[s] == yd[s]).mean() for n, s in sub.items()},
                     "dmF1_vs_ref": m["macro_f1"] - mf(yd, pr),
                     "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
                     "p_le_0": float(np.mean(np.array(d) <= 0)),
                     "folds_better": int(sum(mf(yd[fold == f], pk[fold == f]) > mf(yd[fold == f], pr[fold == f])
                                             for f in (1, 2, 3, 4)))})
    res = pd.DataFrame(rows).round(4)
    res.to_csv(RES / f"{out_name}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else main()
