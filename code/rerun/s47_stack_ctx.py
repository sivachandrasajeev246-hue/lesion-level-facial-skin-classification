"""Step 47: combine the context models already trained on split v2 CV (s40-s46). CPU only, no new network training;
CV folds 1-4 only, the test fold is never loaded into any prediction used here.

Motivated by CV findings of s43-s46: the context variants are strong on different classes (mask pooling and hybrid
features on blackhead, the hybrid ensemble on dark spot), so combining them may help macro-F1.
  C1  equal-weight mean of the probabilities of every pool model                      (nothing fitted)
  C2  stacking: logistic regression on the pool models' log-probabilities              (fitted, nested)
  +b  either of the above plus per-class logit offsets tuned for macro-F1 (s12 tune_bias, fitted, nested)
Nesting: for outer fold k, everything fitted (stacker, offsets) sees only the out-of-fold predictions and labels of the
other three CV folds; for C2+b the offsets are tuned on inner out-of-fold stacker predictions of those three folds.

  python s47_stack_ctx.py   -> results/screen_stack_ctx.csv, stack_ctx_decision.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ckpt import CKPT
from common import OUT, apply_split
from s04_models import RES, cluster_bootstrap, metrics
from s12_summary import tune_bias

FOLDS = (1, 2, 3, 4)
FIXED = ["v2_ctx_set", "v2_ctx_set_full", "v2_ctx_set_b", "v2_ctx_set_cnx", "v2_ctx_set_s_cnx", "v2_ctx_set_s_l3",
         "v2_ctx_set_s_sog", "v2_ctx_set_b_448", "v2_ctx_set_s_sog_448", "v2_ctx_set_b_mpadd",
         "v2_ctx_set_s_sog_mpadd", "v2_ctx_set_b_mprep", "v2_ctx_set_s_sog_mprep"]
PER_FOLD = ["v2_ctx2s_set_k{k}", "v2_ctx_hyb_k{k}"]  # s44 / s46: one leak-free nested model per outer fold
PAIR = ["v2_ctx_set_b", "v2_ctx_set_s_sog"]
PREREG_FILE = RES / "prereg_stack_ctx.json"
PREREG = {
    "written": "2026-11-04, before any C1/C2 score of this step was computed",
    "pool": "every set-transformer context model trained on split v2 CV with 5 seeds x 4 folds in s40-s46 "
            "(13 fixed configs + s44 two-stage + s46 hybrid features = 15 models); excluded: no-context controls and "
            "the stopped single-seed end-to-end model (s42)",
    "variants": {
        "C1": "equal-weight mean of seed-averaged probabilities of all pool models",
        "C2": "StandardScaler + LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000) on the "
              "concatenated log-probabilities of all pool models; fitted per outer fold on the other three folds",
        "C1+b, C2+b": "per-class logit offsets (s12 tune_bias, grid -2..2) fitted per outer fold on the other three "
                      "folds only (C2+b: on inner out-of-fold stacker predictions)",
    },
    "known_before": "nested bias tuning of single models / the s40 pair was already printed in earlier screens "
                    "(pair 0.770 -> 0.763); stated here for disclosure",
    "data": "split v2 CV folds 1-4; fold_v2 0 (test) is never scored in this step",
    "metric": "pooled out-of-fold macro-F1; photo-bootstrap 95% CI (2000 resamples) of the difference to the s40 pair",
    "rule": "take the variant with the highest out-of-fold macro-F1; adopt it only if it beats the s40 pair by "
            ">= +0.01 AND the 95% CI lower bound is > 0; otherwise drop all",
    "after": "no test-fold evaluation in this step; the user decides afterwards",
}


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def one(name):
    hits = sorted((CKPT / "p2ctx").glob(f"{name}__*"))
    assert len(hits) == 1, f"{name}: {hits}"
    return hits[0]


def fold_probs(name, k, test_rows):
    d = one(name.format(k=k)) / f"cv_{k}"
    zs = [np.load(p) for p in sorted(d.glob("seed_*/preds_eval.npz"))]
    assert len(zs) == 5, d
    for z in zs:  # leak guard: no run evaluated or validated on a test row
        assert not test_rows & set(z["eval_idx"]) and not test_rows & set(z["val_idx"]), d
        assert np.array_equal(z["eval_idx"], zs[0]["eval_idx"]), d
    return zs[0]["eval_idx"], np.mean([z["eval_probs"] for z in zs], 0)


def stack_fit_predict(X, y, fit, app):
    sc = StandardScaler().fit(X[fit])
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(X[fit]), y[fit])
    return clf.predict_proba(sc.transform(X[app]))


def main():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y_all, g_all = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    pool = FIXED + PER_FOLD

    idx, fold_of, P = [], [], {n: [] for n in pool}
    for k in FOLDS:
        got = {n: fold_probs(n, k, test_rows) for n in pool}
        i0 = got[pool[0]][0]
        for n, (i, p) in got.items():
            assert np.array_equal(i, i0), (n, k)
            P[n].append(p)
        idx.append(i0)
        fold_of.append(np.full(len(i0), k))
    idx, fold_of = np.concatenate(idx), np.concatenate(fold_of)
    assert not test_rows & set(idx) and set(np.unique(df.fold.values[idx])) == set(FOLDS)
    assert np.array_equal(df.fold.values[idx], fold_of)
    P = {n: np.concatenate(v) for n, v in P.items()}
    y, groups = y_all[idx], g_all[idx]

    probs = {"s40 frozen pair (current best)": np.mean([P[n] for n in PAIR], 0),
             "C1 equal-weight all 15": np.mean([P[n] for n in pool], 0)}
    X = np.hstack([np.log(P[n] + 1e-9) for n in pool])
    c2 = np.zeros_like(probs["C1 equal-weight all 15"])
    c2b = np.zeros(len(y), int)
    for k in FOLDS:
        fit, app = fold_of != k, fold_of == k
        c2[app] = stack_fit_predict(X, y, fit, app)
        inner = np.zeros((fit.sum(), c2.shape[1]))  # inner OOF stacker predictions on the three fitting folds
        fk = fold_of[fit]
        for j in set(FOLDS) - {k}:
            inner[fk == j] = stack_fit_predict(X[fit], y[fit], fk != j, fk == j)
        b = tune_bias(np.log(inner + 1e-9), y[fit])
        c2b[app] = (np.log(c2[app] + 1e-9) + b).argmax(1)
    probs["C2 stacking"] = c2
    preds = {n: p.argmax(1) for n, p in probs.items()}
    c1 = np.log(probs["C1 equal-weight all 15"] + 1e-9)
    c1b = np.zeros(len(y), int)
    for k in FOLDS:
        fit, app = fold_of != k, fold_of == k
        c1b[app] = (c1[app] + tune_bias(c1[fit], y[fit])).argmax(1)
    preds["C1+b"], preds["C2+b"] = c1b, c2b

    rows = [{"model": n, **{m: round(float(v), 4) for m, v in metrics(y, p).items() if not m.startswith("recall_")}}
            for n, p in preds.items()]
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_stack_ctx.csv", index=False)
    ref = preds["s40 frozen pair (current best)"][None]
    out = {f"{v} - s40 pair": cluster_bootstrap(y, ref, preds[v][None], groups)
           for v in ("C1 equal-weight all 15", "C2 stacking", "C1+b", "C2+b")}
    best = max(out, key=lambda k: out[k]["delta_macro_f1"])
    out["best_variant"] = best.split(" - ")[0]
    out["adopt"] = bool(out[best]["delta_macro_f1"] >= 0.01 and out[best]["ci95_low"] > 0)
    json.dump(out, open(RES / "stack_ctx_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
