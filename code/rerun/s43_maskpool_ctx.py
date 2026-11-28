"""Step 43: SAM-mask-pooled embeddings for the best context ensemble. CV only (folds 1-4); the test fold is never scored.

The s40 pair (DINOv2-B + DINOv2-S/SoG set transformers) averages the ViT patch tokens over the whole crop. s11 also
cached the average over the SAM lesion mask only (*_maskpool.npy, same frozen backbones, all rows). Two variants:
  mpadd  global + mask-pooled embeddings of both crops      mprep  mask-pooled embeddings only

  python s43_maskpool_ctx.py cv        pre-register, then both variants x 2 members x 4 folds x 5 seeds
  python s43_maskpool_ctx.py compare   -> results/screen_maskpool_ctx.csv, maskpool_ctx_decision.json
"""
import json
import sys

import numpy as np
import pandas as pd

from ckpt import CKPT
from common import OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap
from s15_ensemble import member_probs, score

PAIR = ["v2_ctx_set_b", "v2_ctx_set_s_sog"]
VARIANTS = {"mpadd": [f"{m}_mpadd" for m in PAIR], "mprep": [f"{m}_mprep" for m in PAIR]}
PREREG_FILE = RES / "prereg_maskpool_ctx.json"
PREREG = {
    "written": "2026-11-04, before any CV run with mask-pooled embeddings in the context model",
    "question": "do SAM-mask-pooled embeddings improve the s40 re-selected context ensemble (DINOv2-B + DINOv2-S/SoG)?",
    "variants": {"mpadd": "global + mask-pooled embeddings of both crops", "mprep": "mask-pooled embeddings only"},
    "change": "only the embedding inputs; set transformer, tabular features, seeds and training settings unchanged",
    "data": "split v2 CV folds 1-4, 5 seeds; fold_v2 0 (test) is never scored in this step",
    "metric": "pooled out-of-fold macro-F1 of the 2-member ensemble (s15_ensemble.score); photo-bootstrap 95% CI "
              "of the difference to the global-embedding pair (s04.cluster_bootstrap, 2000 resamples)",
    "rule": "take the variant with the higher out-of-fold macro-F1; adopt it only if its gain over the global pair "
            "is >= +0.01 AND the 95% CI lower bound is > 0; otherwise drop both",
    "after": "no test-fold evaluation in this step; the user decides afterwards",
}


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def cv():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for members in VARIANTS.values():
        for name in members:
            for fold in (1, 2, 3, 4):
                for seed in SEEDS:
                    S.run_one(name, S.CONFIGS[name], df, "cv", fold, seed)


def compare():
    check_prereg()
    from s40_ctx_v2_reselect import folder
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y, groups = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    names = PAIR + [n for v in VARIANTS.values() for n in v]
    paths = {n: folder(n) for n in names}
    for p in paths.values():  # leak guard: no CV run evaluated or validated on a test row
        for f in (CKPT / p).glob("cv_*/seed_*/preds_eval.npz"):
            z = np.load(f)
            assert not test_rows & set(z["eval_idx"]) and not test_rows & set(z["val_idx"]), f
    sets = {"global (s40 pair)": PAIR, **{f"{k} pair": v for k, v in VARIANTS.items()}}
    rows = [{"model": n, **score([paths[n]], y)} for n in names]
    rows += [{"model": k, **score([paths[m] for m in v], y)} for k, v in sets.items()]
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_maskpool_ctx.csv", index=False)

    def oof(members):
        idx, probs = [], []
        for k in (1, 2, 3, 4):
            got = [member_probs(paths[m], k) for m in members]
            idx.append(got[0][0])
            probs.append(np.mean([g[1] for g in got], 0))
        idx = np.concatenate(idx)
        o = np.argsort(idx)
        return idx[o], np.concatenate(probs).argmax(1)[o]

    i0, p0 = oof(PAIR)
    out = {}
    for k, members in VARIANTS.items():
        i1, p1 = oof(members)
        assert np.array_equal(i0, i1)
        out[f"{k} - global"] = cluster_bootstrap(y[i0], p0[None], p1[None], groups[i0])
    best = max(VARIANTS, key=lambda k: out[f"{k} - global"]["delta_macro_f1"])
    b = out[f"{best} - global"]
    out["best_variant"], out["adopt"] = best, bool(b["delta_macro_f1"] >= 0.01 and b["ci95_low"] > 0)
    json.dump(out, open(RES / "maskpool_ctx_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res[["model", "seeds", "oof_acc", "oof_mF1", "oof_mF1_biastuned"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"cv": cv, "compare": compare}[sys.argv[1]]()
