"""Step 44: two-stage context model. Stage 1 = fine-tuned MobileNetV2 lesion features (the improved recipe without
colour jitter, c0_v2_base); stage 2 = the s13 set transformer on those features. CV only; test fold never scored.

Leak-free nesting. For outer CV fold k (evaluated) the set transformer trains on the other three CV folds, so every
lesion it sees must be embedded by a MobileNetV2 that never trained on that lesion:
  rows of fold k        <- the existing c0_v2_base CV model of fold k (trained on the three other CV folds)
  rows of each fold j   <- an inner model trained on the two CV folds other than j and k (12 inner models)
Fold 0 (test) rows are never embedded (zeros) and never loaded by any CV run.

  python s44_two_stage_ctx.py inner      pre-register, then train the 12 inner MobileNetV2 models (resumable)
  python s44_two_stage_ctx.py embed      -> outputs/embeddings/mnv2ft_k{k}__dual.npy (backbone features, flip TTA)
  python s44_two_stage_ctx.py ctx        set transformer (and a no-context control) per outer fold x 5 seeds
  python s44_two_stage_ctx.py compare    -> results/screen_two_stage_ctx.csv, two_stage_ctx_decision.json
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

import trainutil as T
from ckpt import CKPT
from common import EMB, OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap, metrics

FOLDS = (1, 2, 3, 4)
ENCODER = "c0_v2_base"
INNER = "s44_inner"
PREREG_FILE = RES / "prereg_two_stage_ctx.json"
PREREG = {
    "written": "2026-11-04, before any inner model, embedding or set-transformer run of this step",
    "stage 1": "improved MobileNetV2 recipe without colour jitter (s12 config c0_v2_base), seed 42; features = "
               "backbone output of both crops (2 x 1280), flip-TTA averaged",
    "nesting": "for outer fold k: fold-k rows embedded by the c0_v2_base CV model of fold k; each other CV fold j "
               "embedded by an inner model trained on the two remaining CV folds (exclude_fold=k, eval fold j)",
    "stage 2": "s13 set transformer, default settings (d 128, 2 layers, gwo+geom+shape+contrast + photoctx tabular, "
               "LA loss), 5 seeds; control: the same without context (per-lesion MLP)",
    "data": "split v2 CV folds 1-4; fold_v2 0 (test) is never embedded or scored",
    "metric": "pooled out-of-fold macro-F1 (seed-averaged probabilities); photo-bootstrap 95% CI of differences",
    "rule": "adopt only if the two-stage context model beats the frozen context pair (s40: DINOv2-B + DINOv2-S/SoG) "
            "by >= +0.01 AND the 95% CI lower bound is > 0; other comparisons are descriptive",
    "after": "no test-fold evaluation in this step; the user decides afterwards",
}


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def enc_cfg():
    from s12_configs import CONFIGS
    return CONFIGS[ENCODER]


def inner():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    import s12_train
    df = pd.read_csv(OUT / "features.csv")
    for k in FOLDS:
        for j in FOLDS:
            if j != k:
                s12_train.run_one(f"{INNER}_x{k}", dict(enc_cfg(), exclude_fold=k), df, "cv", j, 42, "p2")


def run_dir(name, fold):
    hits = sorted(CKPT.glob(f"p2/{name}__*"))
    assert len(hits) == 1, hits
    d = hits[0] / f"cv_{fold}" / "seed_42"
    assert (d / "DONE").exists(), d
    return d


@torch.no_grad()
def features_of(ckpt_dir, cfg, df, rows):
    """Backbone features (both crops concatenated) of `rows`, mean of plain and flipped input."""
    import timm
    import s12_train as S
    cfg = {**S.DEFAULT, **cfg}
    _, cols = S.hc_matrix(cfg, df, np.ones(len(df), bool))
    model = S.Net(cfg, len(cols)).to(T.DEV)
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=T.DEV, weights_only=False)["model"])
    model.eval()
    dc = timm.data.resolve_data_config({}, model=model.backbone)
    mean = torch.tensor(dc["mean"], device=T.DEV).view(1, 3, 1, 1)
    std = torch.tensor(dc["std"], device=T.DEV).view(1, 3, 1, 1)
    arrays = [S.array(cfg["rgb"]), S.array(cfg["rgb2"])]
    out = []
    for b, ts in T.Batches(arrays, rows, 128, False):
        x, x2 = ((T.to_float(t) - mean) / std for t in ts)
        with torch.autocast("cuda", dtype=T.AMP_DTYPE):
            z = (model.features(x, x2).float() + model.features(x.flip(3), x2.flip(3)).float()) / 2
        out.append(z.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def embed():
    check_prereg()
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    f = df["fold"].values
    for k in FOLDS:
        path = EMB / f"mnv2ft_k{k}__dual.npy"
        if path.exists():
            continue
        E = np.zeros((len(df), 2560), np.float32)
        rows = np.flatnonzero(f == k)
        E[rows] = features_of(run_dir(ENCODER, k), enc_cfg(), df, rows)
        for j in FOLDS:
            if j != k:
                rows = np.flatnonzero(f == j)
                E[rows] = features_of(run_dir(f"{INNER}_x{k}", j), dict(enc_cfg(), exclude_fold=k), df, rows)
        assert not np.abs(E[f == 0]).any()
        np.save(path, E)
        print(f"  embeddings outer fold {k} saved", flush=True)


def ctx_cfg(k, context):
    return dict(backbone=f"mnv2ft_k{k}", images=["dual"], split="v2", context=context)


def ctx():
    check_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for context, tag in ((True, "set"), (False, "noctx")):
        for k in FOLDS:
            for seed in SEEDS:
                S.run_one(f"v2_ctx2s_{tag}_k{k}", ctx_cfg(k, context), df, "cv", k, seed)


def oof_probs(name_of_fold, seeds="seed_*"):
    """Seed-averaged out-of-fold probabilities over folds 1-4 -> (sorted rows, probs)."""
    idx, probs = [], []
    for k in FOLDS:
        d = name_of_fold(k) / f"cv_{k}"
        zs = [np.load(p) for p in sorted(d.glob(f"{seeds}/preds_eval.npz"))]
        assert zs, d
        idx.append(zs[0]["eval_idx"])
        probs.append(np.mean([z["eval_probs"] for z in zs], 0))
    idx, probs = np.concatenate(idx), np.concatenate(probs)
    o = np.argsort(idx)
    return idx[o], probs[o]


def compare():
    check_prereg()
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y, groups = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    one = lambda pattern: (lambda k: sorted(CKPT.glob(pattern.format(k=k)))[0])
    models = {
        "two-stage context (fine-tuned MNv2 -> set transformer)": (one("p2ctx/v2_ctx2s_set_k{k}__*"), "seed_*"),
        "two-stage, no context (control)": (one("p2ctx/v2_ctx2s_noctx_k{k}__*"), "seed_*"),
        "MobileNetV2 recipe, no colour jitter (stage 1 alone, seed 42)": (one("p2/c0_v2_base__*"), "seed_42"),
    }
    P = {}
    for label, (fn, seeds) in models.items():
        P[label] = oof_probs(fn, seeds)
    from s40_ctx_v2_reselect import folder
    pair = [oof_probs(lambda k, n=n: CKPT / folder(n)) for n in ("v2_ctx_set_b", "v2_ctx_set_s_sog")]
    assert np.array_equal(pair[0][0], pair[1][0])
    P["frozen context pair (s40, current best)"] = (pair[0][0], (pair[0][1] + pair[1][1]) / 2)
    ref_idx = P["frozen context pair (s40, current best)"][0]
    rows = []
    for label, (idx, pr) in P.items():
        assert np.array_equal(idx, ref_idx) and not test_rows & set(idx)
        m = metrics(y[idx], pr.argmax(1))
        rows.append({"model": label, **{k: round(float(v), 4) for k, v in m.items()}})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_two_stage_ctx.csv", index=False)
    new = P["two-stage context (fine-tuned MNv2 -> set transformer)"][1].argmax(1)[None]
    g = groups[ref_idx]
    out = {f"two-stage context - {label}": cluster_bootstrap(y[ref_idx], P[label][1].argmax(1)[None], new, g)
           for label in P if not label.startswith("two-stage context")}
    ref = out["two-stage context - frozen context pair (s40, current best)"]
    out["adopt"] = bool(ref["delta_macro_f1"] >= 0.01 and ref["ci95_low"] > 0)
    json.dump(out, open(RES / "two_stage_ctx_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(res[["model", "accuracy", "macro_f1", "weighted_f1"] + [c for c in res.columns if c.startswith("f1_")]]
              .to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"inner": inner, "embed": embed, "ctx": ctx, "compare": compare}[sys.argv[1]]()
