"""Step 46: hybrid context models, frozen DINOv2 views + the fine-tuned MobileNetV2 view of s44. CV only (folds 1-4);
the test fold is never scored.

s44 showed that photo context adds ~+0.06 macro-F1 on both frozen DINOv2 and fine-tuned MobileNetV2 features, and that
a single two-stage MobileNetV2 context model ties a single frozen DINOv2 member; the s40 pair gains from combining two
members. The two feature families see the lesions differently, so they may make different errors:
  A  ensemble   mean probabilities of DINOv2-B + DINOv2-S/SoG (s40) + two-stage MobileNetV2 context (s44); no training
  B  features   one set transformer on [fine-tuned MobileNetV2 (s44, leak-free nested) | DINOv2-S | DINOv2-B] tokens

  python s46_hybrid_ctx.py cv        pre-register, build the B embeddings per outer fold, B x 4 folds x 5 seeds
  python s46_hybrid_ctx.py compare   -> results/screen_hybrid_ctx.csv, hybrid_ctx_decision.json
"""
import json
import sys

import numpy as np
import pandas as pd

from ckpt import CKPT
from common import EMB, OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap, metrics
from s44_two_stage_ctx import FOLDS, oof_probs

PREREG_FILE = RES / "prereg_hybrid_ctx.json"
PREREG = {
    "written": "2026-11-04, before any hybrid ensemble score or hybrid-feature run",
    "variants": {
        "A ensemble": "equal-weight mean of out-of-fold probabilities: s40 v2_ctx_set_b + v2_ctx_set_s_sog (5 seeds "
                      "each) + s44 two-stage MobileNetV2 context (5 seeds); no training, no weights tuned",
        "B features": "s13 set transformer (default settings, gwo+geom+shape+contrast+sog + photoctx tabular), tokens "
                      "= s44 nested fine-tuned MobileNetV2 features (2560) + DINOv2-S and DINOv2-B embeddings of both "
                      "crops (2 x 384 + 2 x 768); 5 seeds",
    },
    "data": "split v2 CV folds 1-4; fold_v2 0 (test) is never scored in this step",
    "metric": "pooled out-of-fold macro-F1; photo-bootstrap 95% CI of the difference to the s40 frozen pair",
    "rule": "take the variant with the higher out-of-fold macro-F1; adopt it only if it beats the s40 pair by "
            ">= +0.01 AND the 95% CI lower bound is > 0; otherwise drop both",
    "after": "no test-fold evaluation in this step; the user decides afterwards",
}
DINO = [("dinov2_s", "tight13"), ("dinov2_s", "ctx25"), ("dinov2_b", "tight13"), ("dinov2_b", "ctx25")]


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def b_cfg(k):
    return dict(backbone=f"hyb_k{k}", images=["all"], split="v2",
                tabular=["gwo", "geom", "shape", "contrast", "sog"])


def cv():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    dino = np.hstack([np.load(EMB / f"{b}__{i}.npy") for b, i in DINO]).astype(np.float32)
    for k in FOLDS:
        p = EMB / f"hyb_k{k}__all.npy"
        if not p.exists():
            np.save(p, np.hstack([np.load(EMB / f"mnv2ft_k{k}__dual.npy"), dino]))
            print(f"  hybrid embeddings outer fold {k} saved", flush=True)
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for k in FOLDS:
        for seed in SEEDS:
            S.run_one(f"v2_ctx_hyb_k{k}", b_cfg(k), df, "cv", k, seed)


def compare():
    check_prereg()
    from s40_ctx_v2_reselect import folder
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y, groups = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    one = lambda pattern: (lambda k: sorted(CKPT.glob(pattern.format(k=k)))[0])
    P = {n: oof_probs(lambda k, n=n: CKPT / folder(n)) for n in ("v2_ctx_set_b", "v2_ctx_set_s_sog")}
    P["two-stage MNv2 context (s44)"] = oof_probs(one("p2ctx/v2_ctx2s_set_k{k}__*"))
    P["B hybrid features"] = oof_probs(one("p2ctx/v2_ctx_hyb_k{k}__*"))
    idx = P["v2_ctx_set_b"][0]
    for k, (i, _) in P.items():
        assert np.array_equal(i, idx) and not test_rows & set(i), k
    pr = {k: v[1] for k, v in P.items()}
    pr["s40 frozen pair (current best)"] = (pr["v2_ctx_set_b"] + pr["v2_ctx_set_s_sog"]) / 2
    pr["A hybrid ensemble"] = (pr["v2_ctx_set_b"] + pr["v2_ctx_set_s_sog"] + pr["two-stage MNv2 context (s44)"]) / 3
    rows = [{"model": k, **{m: round(float(v), 4) for m, v in metrics(y[idx], p.argmax(1)).items()}}
            for k, p in pr.items()]
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_hybrid_ctx.csv", index=False)
    ref = pr["s40 frozen pair (current best)"].argmax(1)[None]
    out = {f"{v} - s40 pair": cluster_bootstrap(y[idx], ref, pr[v].argmax(1)[None], groups[idx])
           for v in ("A hybrid ensemble", "B hybrid features")}
    best = max(out, key=lambda k: out[k]["delta_macro_f1"])
    out["best_variant"] = best.split(" - ")[0]
    out["adopt"] = bool(out[best]["delta_macro_f1"] >= 0.01 and out[best]["ci95_low"] > 0)
    json.dump(out, open(RES / "hybrid_ctx_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40):
        print(res[["model", "accuracy", "macro_f1", "weighted_f1"] + [c for c in res.columns if c.startswith("f1_")]]
              .to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"cv": cv, "compare": compare}[sys.argv[1]]()
