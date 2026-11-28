"""Step 40: re-select the context-ensemble members on duplicate-free split-v2 CV (folds 1-4; test fold never used).

The s22 context ensemble (pre-registered, evaluated once on the v2 test fold) took its 3 members from v1 CV
(s15, screen_ensembles.csv), where duplicate photo clusters crossed CV folds. Here every set-transformer candidate
is rerun on v2 CV x 5 seeds and the members are chosen by a rule written down before any run (PREREG below).

  python s40_ctx_v2_reselect.py cv         pre-register, then all candidates x 4 folds x 5 seeds (resumable)
  python s40_ctx_v2_reselect.py select     -> results/screen_ensembles_v2.csv, ctx_v2_reselect_choice.json
  python s40_ctx_v2_reselect.py evaluate   -> results/ctx_v2_reselect_scores.{csv,json}
"""
import json
import sys

import numpy as np
import pandas as pd

from ckpt import CKPT
from common import OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap, mcnemar_test, metrics
from s15_ensemble import score

PREREG_FILE = RES / "prereg_ctx_v2_reselect.json"
CANDIDATES = ["v2_ctx_set", "v2_ctx_set_full", "v2_ctx_set_b", "v2_ctx_set_cnx", "v2_ctx_set_s_cnx",
              "v2_ctx_set_s_l3", "v2_ctx_set_s_sog"]
S22_MEMBERS = ["v2_ctx_set_cnx", "v2_ctx_set_s_l3", "v2_ctx_set_s_sog"]
CROP_ONLY = ["v2_ctx_noctx", "v2_ctx_noctx_s_cnx"]
PREREG = {
    "written": "2026-11-03, before any split-v2 CV run of the context candidates",
    "split": "v2 CV, folds 1-4 (fold_v2 0 = test, never loaded)",
    "seeds": "common.SEEDS (5), probabilities averaged over seeds per fold (s15_ensemble.score)",
    "candidates": CANDIDATES,
    "rule": "rank candidates by out-of-fold macro-F1; ensemble = top-k by that rank (probabilities averaged), "
            "k = 1..7 chosen by out-of-fold macro-F1; ties -> smaller k",
    "decision": {
        "same members as s22 (" + ", ".join(S22_MEMBERS) + ")":
            "s22 test scores stand as the final result; no new test use",
        "different members": "train the new ensemble on folds 1-4 (5 seeds) and evaluate it once on the test fold, "
                             "reported as post-hoc next to the pre-registered s22 score",
    },
    "metrics": "accuracy, macro-F1, weighted F1, macro recall, per-class F1 and recall; seed SD; 5-seed ensemble; "
               "photo-bootstrap 95% CI; external v2 main subset (fine / coarse / agreed)",
    "descriptive_only": "v1 hand-picked combos and the exhaustive best subset are reported but never used to choose",
}


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def folder(name):
    hits = sorted((CKPT / "p2ctx").glob(f"{name}__*"))
    assert len(hits) == 1, f"{name}: {hits}"
    return f"p2ctx/{hits[0].name}"


def cv():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for name in CANDIDATES + CROP_ONLY:
        for fold in (1, 2, 3, 4):
            for seed in SEEDS:
                S.run_one(name, S.CONFIGS[name], df, "cv", fold, seed)


def oof(members, y):
    """Out-of-fold ensemble predictions (argmax), same averaging as s15_ensemble.score."""
    from s15_ensemble import member_probs
    idx, probs = [], []
    for k in (1, 2, 3, 4):
        got = [member_probs(m, k) for m in members]
        assert all(np.array_equal(g[0], got[0][0]) for g in got)
        idx.append(got[0][0])
        probs.append(np.mean([g[1] for g in got], 0))
    return np.concatenate(idx), np.concatenate(probs).argmax(1)


def select():
    check_prereg()
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y = df["class"].values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    paths = {n: folder(n) for n in CANDIDATES + CROP_ONLY}
    for p in paths.values():  # leak guard: no CV run ever evaluated or validated on a test row
        for z in (CKPT / p).glob("cv_*/seed_*/preds_eval.npz"):
            z = np.load(z)
            assert not test_rows & set(z["eval_idx"]) and not test_rows & set(z["val_idx"]), p
    rows = []
    single = {}
    for n in CANDIDATES + CROP_ONLY:
        r = score([paths[n]], y)
        assert r["seeds"] == len(SEEDS), n
        rows.append({"ensemble": n, "role": "candidate" if n in CANDIDATES else "crop-only member", **r})
        if n in CANDIDATES:
            single[n] = r["oof_mF1"]
    ranked = sorted(CANDIDATES, key=lambda n: -single[n])
    best_k, best = None, -1
    for k in range(1, len(ranked) + 1):
        r = score([paths[n] for n in ranked[:k]], y)
        rows.append({"ensemble": f"top-{k}: " + " + ".join(ranked[:k]), "role": "rule", **r})
        if r["oof_mF1"] > best:
            best_k, best = k, r["oof_mF1"]
    chosen = sorted(ranked[:best_k])
    for label, members in {"s22 pre-registered context ensemble": S22_MEMBERS,
                           "crop-only ensemble (s22)": CROP_ONLY}.items():
        rows.append({"ensemble": label, "role": "reference", **score([paths[n] for n in members], y)})
    from itertools import combinations
    ex = max(((c, score([paths[n] for n in c], y)["oof_mF1"]) for k in range(1, len(CANDIDATES) + 1)
              for c in combinations(CANDIDATES, k)), key=lambda t: t[1])
    rows.append({"ensemble": "exhaustive best subset: " + " + ".join(ex[0]), "role": "descriptive only",
                 **score([paths[n] for n in ex[0]], y)})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_ensembles_v2.csv", index=False)

    groups = df.group.values
    idx_c, p_c = oof([paths[n] for n in chosen], y)
    idx_o, p_o = oof([paths[n] for n in CROP_ONLY], y)
    assert np.array_equal(np.sort(idx_c), np.sort(idx_o))
    o = np.argsort(idx_c), np.argsort(idx_o)
    idx = idx_c[o[0]]
    boot = cluster_bootstrap(y[idx], p_o[o[1]][None], p_c[o[0]][None], groups[idx])
    choice = {"ranking": {n: single[n] for n in ranked}, "chosen_k": best_k, "chosen": chosen,
              "chosen_oof_mF1": best, "same_as_s22": chosen == sorted(S22_MEMBERS),
              "oof context (chosen) vs crop-only, macro-F1": boot}
    json.dump(choice, open(RES / "ctx_v2_reselect_choice.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
        print(res[["ensemble", "role", "seeds", "oof_acc", "oof_mF1", "oof_mF1_biastuned"]].to_string(index=False))
    print(json.dumps(choice, indent=1))


def photo_ci(y, P, groups, n=2000, seed=0):
    """95% photo-bootstrap CI of accuracy and macro-F1 (mean over the seed rows of P)."""
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in ug}
    acc, mf1 = [], []
    for _ in range(n):
        i = np.concatenate([by_g[g] for g in rng.choice(ug, len(ug))])
        acc.append(np.mean([accuracy_score(y[i], p[i]) for p in P]))
        mf1.append(np.mean([f1_score(y[i], p[i], average="macro") for p in P]))
    return {"accuracy_ci95": [round(float(np.percentile(acc, q)), 4) for q in (2.5, 97.5)],
            "macro_f1_ci95": [round(float(np.percentile(mf1, q)), 4) for q in (2.5, 97.5)]}


def chosen_members():
    return json.load(open(RES / "ctx_v2_reselect_choice.json"))["chosen"]


def final():
    """Case (b): train the newly chosen members on folds 1-4 (5 seeds); members already trained by s22 are skipped."""
    check_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for name in chosen_members():
        for seed in SEEDS:
            S.run_one(name, S.CONFIGS[name], df, "final", 0, seed)


def test_probs(members, te_idx):
    from s14_final import member_dir
    probs = []
    for m in members:
        zs = [np.load(member_dir("ctx:" + m) / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in SEEDS]
        assert all(np.array_equal(z["eval_idx"], te_idx) for z in zs)
        probs.append(np.stack([z["eval_probs"] for z in zs]))
    return np.mean(probs, 0)  # (seeds, N, C)


def summary(y, sp, groups):
    per_seed = sp.argmax(2)
    ms = [metrics(y, p) for p in per_seed]
    mean = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
    sd = {k + "_sd": round(float(np.std([m[k] for m in ms], ddof=1)), 4) for k in ("accuracy", "macro_f1", "weighted_f1")}
    ens = {k: round(float(v), 4) for k, v in metrics(y, sp.mean(0).argmax(1)).items()}
    return per_seed, {**mean, **sd, **photo_ci(y, per_seed, groups)}, \
        {**ens, **photo_ci(y, sp.mean(0).argmax(1)[None], groups)}


def evaluate():
    """One test-fold evaluation of the re-selected ensemble (refuses to run twice)."""
    check_prereg()
    out_f = RES / "ctx_v2_reselect_scores.json"
    assert not out_f.exists(), "evaluated already: the test fold is opened once for this step"
    from s22_final_v2 import data_v2
    from s37_posthoc_context import per_seed_preds
    D = data_v2()
    y, groups, te_idx = D.y[D.te], D.df.loc[D.te, "group"].values, np.flatnonzero(D.te)
    chosen = chosen_members()
    case = "a" if chosen == sorted(S22_MEMBERS) else "b"
    per_new, mean_new, ens_new = summary(y, test_probs(chosen, te_idx), groups)
    per_old, mean_old, ens_old = summary(y, test_probs(S22_MEMBERS, te_idx), groups)
    ref = pd.read_csv(RES / "final_v2_models.csv")
    ref = ref[ref.model.str.startswith("Context ensemble") & ~ref.model.str.contains("ensemble]")].iloc[0]
    assert abs(ref.macro_f1 - mean_old["macro_f1"]) < 1e-3, "s22 context ensemble not reproduced"
    P = per_seed_preds(D)
    cmp = {f"re-selected vs {k}": {**cluster_bootstrap(y, ref_p, per_new, groups),
                                   "mcnemar_seed42": mcnemar_test(y, ref_p[0], per_new[0])}
           for k, ref_p in (("s22 context ensemble", per_old), ("main (improved MobileNetV2)", P["main"]),
                            ("crop-only ensemble", P["crop"]))}
    out = {"case": case + (": members unchanged" if case == "a" else
                           ": members changed on v2 CV; one post-hoc test evaluation (pre-registered rule)"),
           "members": chosen,
           "test_mean_of_5_seeds": mean_new, "test_5_seed_ensemble": ens_new,
           "s22_context_ensemble_mean_of_5_seeds": mean_old, "s22_context_ensemble_5_seed_ensemble": ens_old,
           "comparisons_posthoc (delta = re-selected - other; mcnemar a = other, b = re-selected)": cmp}
    json.dump(out, open(out_f, "w"), indent=2)
    pd.DataFrame([{"model": "Context ensemble, v2-CV re-selected (mean of 5 seeds)", **mean_new},
                  {"model": "Context ensemble, v2-CV re-selected [5-seed ensemble]", **ens_new},
                  {"model": "Context ensemble, s22 pre-registered (mean of 5 seeds)", **mean_old},
                  {"model": "Context ensemble, s22 pre-registered [5-seed ensemble]", **ens_old}]).to_csv(
        RES / "ctx_v2_reselect_scores.csv", index=False)
    print(json.dumps(out, indent=1))


def external():
    """External Facial Skin scores of the re-selected ensemble with the s23 code; separate output files."""
    check_prereg()
    import torch
    import s13_context as S13
    import s23_external as X
    label = "Context ensemble, v2-CV re-selected"
    which = "v2reselect"
    assert not (X.XR / f"external_{which}_models.csv").exists(), "external evaluated already"
    names = chosen_members()
    bbs = set()
    for n in names:
        b = {**S13.DEFAULT, **S13.CONFIGS[n]}["backbone"]
        bbs.update(b if isinstance(b, list) else [b])
    bbs = sorted(bbs)
    missing = {b: ["tight13", "ctx25"] for b in bbs
               if not all((X.XO / "emb" / f"{b}__{i}.npy").exists() for i in ("tight13", "ctx25"))}
    if missing:  # frozen embeddings of the external crops, same code path as s23.embeddings
        saved = X.EMBEDS
        X.EMBEDS = missing
        with torch.no_grad():
            X.embeddings()
        X.EMBEDS = saved
    rois = pd.read_csv(X.XO / "rois.csv")
    F = pd.read_csv(X.XO / "features_v2.csv")
    emb = {f"{b}__{i}": np.load(X.XO / "emb" / f"{b}__{i}.npy") for b in bbs for i in ("tight13", "ctx25")}
    _, _, sel_rows = X.ext_sets(rois)
    preds = X.predict_set(label, {label: ["ctx:" + n for n in names]}, "v2", rois, F, emb)
    results = []
    for subset in X.SUBSETS:
        ext, P, probs, m = X.subset_view(subset, preds, sel_rows)
        results.append({"set": which, "model": label, "subset": subset,
                        **X.score(ext["class"].values[m], P[:, m], ext.group.values[m], probs[:, m])})
    res = pd.DataFrame(results).round(4)
    res.to_csv(X.XR / f"external_{which}_models.csv", index=False)
    saved = {}
    for k, (ext, P, probs) in preds.items():
        saved[f"{label}|{k}|rows"], saved[f"{label}|{k}|pred"], saved[f"{label}|{k}|probs"] = ext.index.values, P, probs
    np.savez_compressed(X.XR / f"external_{which}_preds.npz", **saved)
    print(res.to_string(index=False))
    X.extra_scores(which, {label: preds}, sel_rows)


if __name__ == "__main__":
    {"cv": cv, "select": select, "final": final, "evaluate": evaluate, "external": external}[sys.argv[1]]()
