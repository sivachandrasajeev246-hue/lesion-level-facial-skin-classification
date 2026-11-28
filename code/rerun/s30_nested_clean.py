"""Step 30: leak-free (nested) cleanlab flags for the fx_clean check (reviewer-revision plan, task 1).

The s28 flags came from out-of-fold probabilities of models that had trained on the eval fold, so choosing which
training rows to drop for eval fold f used information from fold f. Here, for each CV eval fold f (split v2, folds
1-4; test fold 0 never read), the flags for the training rows are computed from fold f's three training folds only:
leave-one-fold-out over those three folds with a cheap classifier (logistic regression on frozen MobileNetV2 /
ConvNeXt-T embeddings + the handcrafted colour/texture features), then cleanlab.find_label_issues as in s28.

  python s30_nested_clean.py        (python s30_nested_clean.py ref -> only the non-nested control flags)
Outputs: outputs/diagnose/problems/cleanlab_flags_nested.csv  (row, eval_fold, class, pred, self_conf)
         outputs/diagnose/problems/nested_clean_summary.md     (flag rates, overlap with the s28 flags)
"""
import sys

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import CLASSES, OUT, apply_split

PDIR = OUT / "diagnose" / "problems"
EMB = ["mobilenetv2__tight13", "mobilenetv2__ctx25", "convnext_tiny__ctx25"]
CV = (1, 2, 3, 4)


def features(df):
    hc = df.loc[:, "R_mean":"glcm_entropy"].values.astype(np.float32)
    return np.hstack([np.load(OUT / "embeddings" / f"{e}.npy") for e in EMB] + [hc, np.log1p(df[["roi_w", "roi_h"]].values)])


def oof_probs(X, y, fold, folds):
    """Leave-one-fold-out probabilities for the rows of `folds`, using only those folds."""
    P = np.zeros((len(y), len(CLASSES)))
    for g in folds:
        tr = np.isin(fold, folds) & (fold != g)
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        P[fold == g] = clf.predict_proba(sc.transform(X[fold == g]))
    return P


def flags(P, y, rows):
    issues = find_label_issues(y[rows], P[rows], return_indices_ranked_by="self_confidence", n_jobs=1)
    r = rows[issues]
    return pd.DataFrame({"row": r, "class": y[r], "pred": P[r].argmax(1), "self_conf": P[r, y[r]]})


def main():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    X, y, fold = features(df), df["class"].values, df.fold.values
    old = set(pd.read_csv(PDIR / "cleanlab_flags_v2.csv").row)
    cv_rows = np.flatnonzero(np.isin(fold, CV))

    # reference: the same classifier fit across all four CV folds (non-nested, like s28) -> quality + overlap check
    P_all = oof_probs(X, y, fold, CV)
    mf = f1_score(y[cv_rows], P_all[cv_rows].argmax(1), average="macro")
    ref_fl = flags(P_all, y, cv_rows)
    ref_fl.to_csv(PDIR / "cleanlab_flags_lr.csv", index=False)  # control: same classifier, not nested (fx_clean_lr)
    ref = set(ref_fl.row)
    if len(sys.argv) > 1 and sys.argv[1] == "ref":
        return
    S = ["# Nested cleanlab flags (s30)\n",
         f"Classifier: logistic regression on {', '.join(EMB)} + handcrafted features; "
         f"CV leave-one-fold-out macro-F1 = {mf:.3f} (fine-tuned c2_caug: 0.707).",
         f"Non-nested flags with this classifier: {len(ref)}; overlap with s28 flags ({len(old)}): "
         f"{len(ref & old)} ({len(ref & old) / len(old):.1%} of s28).\n",
         "| eval fold | training rows | flagged | share | overlap with s28 flags |", "|---|---|---|---|---|"]
    out = []
    for f in CV:
        inner = tuple(g for g in CV if g != f)
        P = oof_probs(X, y, fold, inner)  # fold f never seen
        fl = flags(P, y, np.flatnonzero(np.isin(fold, inner))).assign(eval_fold=f)
        out.append(fl)
        n_tr = int(np.isin(fold, inner).sum())
        ov = len(set(fl.row) & old)
        S.append(f"| {f} | {n_tr} | {len(fl)} | {len(fl) / n_tr:.1%} | {ov} ({ov / max(len(fl), 1):.1%}) |")
        print(S[-1], flush=True)
    pd.concat(out)[["row", "eval_fold", "class", "pred", "self_conf"]].to_csv(PDIR / "cleanlab_flags_nested.csv",
                                                                               index=False)
    (PDIR / "nested_clean_summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))


if __name__ == "__main__":
    main()
