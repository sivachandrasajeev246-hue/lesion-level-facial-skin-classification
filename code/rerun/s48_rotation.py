"""Step 48: pre-registered 5-fold rotation (nested CV) on split v2: every photo is a test photo exactly once.

Turn t = 0..4: outer test = fold_v2 t; the other four folds are the development data (split "v2r<t>": fold t is
relabelled 0, fold 0 relabelled t, so every existing guard on "fold 0 = test" applies unchanged). Inside each turn,
everything that looks at labels is redone on the four development folds only:
  - GWO-PSO hand-crafted feature selection (s03, manuscript method hybrid_bal_wf1)  -> feature_selection_rot/t<t>/
  - main model: Improved MobileNetV2 (s22 recipe v2_mnv2_dual) + its no-handcrafted-features ablation, 5 seeds
  - context ensemble: the s40 member-selection rule rerun on inner CV (4 folds x 7 candidates x 5 seeds), then the
    chosen members trained on all four folds, 5 seeds; crop-only ensemble (fixed members, as s22)
Then each model is scored once on its outer test fold; the five turns are pooled (each lesion predicted once per seed).

  python s48_rotation.py check      dry run: split / leak guards / feature hooks (no training, no scores)
  python s48_rotation.py gwo        GWO-PSO per turn (CPU, ~40 min each, resumable)
  python s48_rotation.py ctx        context inner CV + selection + finals, crop-only finals (resumable)
  python s48_rotation.py mnv2       main model + ablation, 5 turns x 5 seeds (resumable)
  python s48_rotation.py evaluate   the one scoring of all outer test folds -> results/rotation_*.{csv,json}
"""
import json
import sys

import numpy as np
import pandas as pd

from ckpt import CKPT
from common import OUT, SEEDS, apply_split, load_features
from s04_models import RES, cluster_bootstrap, mcnemar_test, metrics

TURNS = (0, 1, 2, 3, 4)
ROT_FS = OUT / "feature_selection_rot"
CANDIDATES = ["v2_ctx_set", "v2_ctx_set_full", "v2_ctx_set_b", "v2_ctx_set_cnx", "v2_ctx_set_s_cnx",
              "v2_ctx_set_s_l3", "v2_ctx_set_s_sog"]  # = s40
CROP_ONLY = ["v2_ctx_noctx", "v2_ctx_noctx_s_cnx"]  # = s22
MNV2 = {"main": "v2_mnv2_dual", "ablation_nohc": "v2_mnv2_dual_nohc"}  # = s22
PREREG_FILE = RES / "prereg_rotation.json"
PREREG = {
    "written": "2026-11-04, before any GWO-PSO, training run or score of this step",
    "design": "5-fold rotation on split v2 (duplicate clusters kept within one fold); turn t: outer test = fold_v2 t, "
              "development = the other four folds; each lesion is scored exactly once (per seed)",
    "per_turn_on_development_folds_only": [
        "GWO-PSO feature selection (s03 hybrid_bal_wf1, same settings)",
        "Improved MobileNetV2 main model (s22 recipe v2_mnv2_dual) and its no-handcrafted ablation "
        "(v2_mnv2_dual_nohc), 5 seeds, early stopping on a grouped 10% of the development folds",
        "context ensemble: s40 rule on inner 4-fold CV (rank the 7 candidates by out-of-fold macro-F1, ensemble = "
        "top-k, k = 1..7 by out-of-fold macro-F1, ties -> smaller k), chosen members retrained on all four folds",
        "crop-only ensemble (s22 members, fixed)",
    ],
    "models_reported": ["Improved MobileNetV2 (main)", "Ablation: without handcrafted features",
                        "Context ensemble (nested selection)", "Crop-only ensemble"],
    "metrics": "pooled over the 5 outer test folds: accuracy, macro-F1, weighted F1, macro recall, per-class F1 and "
               "recall; mean and SD over seeds; 5-seed ensemble; photo-bootstrap 95% CI; per-turn table",
    "comparisons": ["main vs ablation_nohc (handcrafted-feature effect)", "context vs main", "context vs crop-only"],
    "main_model": "Improved MobileNetV2, unchanged whatever the rotation scores",
    "disclosures": [
        "recipes and candidate lists were designed on these data (folds 1-4 CV, earlier v1 CV) before this step",
        "fold_v2 0 was already the test fold of s22 / s34 / s40; here it is one of five outer folds",
        "feature imputation in s10 used medians over all rows (label-free)",
        "frozen backbones are ImageNet / DINOv2 pre-trained (no labels of this dataset)",
    ],
    "scored_once": "evaluate refuses to run twice",
}


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def ensure_prereg():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()


def gwo_file(t):
    return ROT_FS / f"t{t}" / "hybrid_bal_wf1.json"


def ctx_cfg(name, t):
    import s13_context as S
    return dict(S.CONFIGS[name], split=f"v2r{t}", gwo_sel=str(gwo_file(t)))


def mnv2_cfg(name, t):
    import s12_configs as C
    cfg = dict(C.CONFIGS[name], split=f"v2r{t}")
    if cfg.get("hc") not in (None, "none"):
        cfg["gwo_sel"] = str(gwo_file(t))
    return cfg


def folder(phase, name):
    hits = sorted((CKPT / phase).glob(f"{name}__*"))
    assert len(hits) == 1, f"{phase}/{name}: {hits}"
    return hits[0]


# ---------------------------------------------------------------------------------------------------------- check
def check():
    df = pd.read_csv(OUT / "features.csv")
    v2 = apply_split(df, "v2")
    cl = pd.read_csv(OUT / "split_v2.csv")
    print("split_v2 columns:", list(cl.columns))
    seen = np.zeros(len(df), int)
    for t in TURNS:
        r = apply_split(df, f"v2r{t}")
        te = r.fold.values == 0
        assert np.array_equal(te, v2.fold.values == t)
        assert not set(r.group[te]) & set(r.group[~te])
        m = cl.set_index("group")["cluster"]  # s19 duplicate clusters must never straddle test / development
        assert not set(m.reindex(r.group[te])) & set(m.reindex(r.group[~te]))
        import trainutil as T
        for k in (1, 2, 3, 4):
            tr, val, ev = T.dev_split(r, "cv", k, 42)
            assert not (te & (tr | val | ev)).any()
        tr, val, ev = T.dev_split(r, "final", 0, 42)
        assert np.array_equal(ev, te) and not (te & (tr | val)).any()
        seen += te
        print(f"turn {t}: test lesions {te.sum()}, photos {r.group[te].nunique()}, dev lesions {(~te).sum()}")
    assert (seen == 1).all(), "every lesion must be a test lesion exactly once"
    # feature hooks with a selection that needs columns outside features_v2.csv
    import s12_train
    import s13_context as S
    probe = OUT / "feature_selection" / "gwo_bal_wf1.json"
    X, _ = S.features(dict(S.DEFAULT, **S.CONFIGS["v2_ctx_set_s_sog"], gwo_sel=str(probe)), df)
    cfg = {**s12_train.DEFAULT, **mnv2_cfg("v2_mnv2_dual", 1)}
    H, cols = s12_train.hc_matrix({**cfg, "gwo_sel": str(probe)}, df, np.ones(len(df), bool))
    print("context X", X.shape, "NaN", int(np.isnan(X).sum()), "| mnv2 hc", H.shape, cols)
    _, base = s12_train.hc_matrix({**cfg, "gwo_sel": None}, df, np.ones(len(df), bool))
    old = json.load(open(OUT / "features_v2_groups.json"))
    assert base == [c for g in "gwo+geom+shape+contrast".split("+") for c in old[g]], "old behaviour changed"
    print("CHECK OK")


# ------------------------------------------------------------------------------------------------------------ gwo
def gwo():
    ensure_prereg()
    import s03_fs as F
    df, feat_cols = load_features()
    for t in TURNS:
        out = gwo_file(t)
        if out.exists():
            print(f"turn {t}: GWO-PSO done, skipped", flush=True)
            continue
        r = apply_split(df, f"v2r{t}")
        dev = r.fold.values != 0
        F.FS_DIR = out.parent
        F.FS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"turn {t}: GWO-PSO on {dev.sum()} development lesions", flush=True)
        F.run_variant("hybrid_bal_wf1", r.loc[dev, feat_cols].values, r.loc[dev, "class"].values,
                      r.loc[dev, "group"].values, feat_cols, None)


# ------------------------------------------------------------------------------------------------------------ ctx
def score_folder(paths, y):
    from s15_ensemble import score
    paths = paths if isinstance(paths, list) else [paths]
    return score([str(p.relative_to(CKPT)) for p in paths], y)


def select(t, y):
    paths = {n: folder("p2ctx", f"rot{t}_{n}") for n in CANDIDATES}
    single = {}
    for n, p in paths.items():
        r = score_folder(p, y)
        assert r["seeds"] == len(SEEDS), n
        single[n] = r["oof_mF1"]
    ranked = sorted(CANDIDATES, key=lambda n: -single[n])
    best_k, best = None, -1
    for k in range(1, len(ranked) + 1):
        m = score_folder([paths[n] for n in ranked[:k]], y)["oof_mF1"]
        if m > best:
            best_k, best = k, m
    return {"ranking": single, "chosen_k": best_k, "chosen": sorted(ranked[:best_k]), "chosen_oof_mF1": best}


def ctx():
    ensure_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    y = df["class"].values
    choice_f = RES / "rotation_ctx_choice.json"
    choice = json.load(open(choice_f)) if choice_f.exists() else {}
    for t in TURNS:
        assert gwo_file(t).exists(), f"run gwo first (turn {t})"
        for n in CANDIDATES:
            for k in (1, 2, 3, 4):
                for seed in SEEDS:
                    S.run_one(f"rot{t}_{n}", ctx_cfg(n, t), df, "cv", k, seed)
        if str(t) not in choice:
            choice[str(t)] = select(t, y)
            json.dump(choice, open(choice_f, "w"), indent=2)
        print(f"turn {t}: chosen {choice[str(t)]['chosen']}", flush=True)
        for n in sorted(set(choice[str(t)]["chosen"]) | set(CROP_ONLY)):
            for seed in SEEDS:
                S.run_one(f"rot{t}_{n}", ctx_cfg(n, t), df, "final", 0, seed)


# ----------------------------------------------------------------------------------------------------------- mnv2
def mnv2():
    ensure_prereg()
    import s12_train
    df = pd.read_csv(OUT / "features.csv")
    for t in TURNS:
        assert gwo_file(t).exists(), f"run gwo first (turn {t})"
        for name in MNV2.values():
            for seed in SEEDS:
                s12_train.run_one(f"rot{t}_{name}", mnv2_cfg(name, t), df, "final", 0, seed, "rot")


# ------------------------------------------------------------------------------------------------------- evaluate
def outer_probs(phase, names, t, te_idx):
    """(seeds, N_test_t, C): member probabilities averaged, per seed."""
    out = []
    for n in names:
        d = folder(phase, f"rot{t}_{n}") / "final_0"
        zs = [np.load(d / f"seed_{s}" / "preds_eval.npz") for s in SEEDS]
        for z in zs:
            assert np.array_equal(z["eval_idx"], te_idx), d
            assert not set(z["val_idx"]) & set(te_idx), d
        out.append(np.stack([z["eval_probs"] for z in zs]))
    return np.mean(out, 0)


def photo_ci(y, P, groups, n=2000, seed=0):
    from s40_ctx_v2_reselect import photo_ci as ci
    return ci(y, P, groups, n, seed)


def evaluate():
    check_prereg()
    out_f = RES / "rotation_scores.json"
    assert not out_f.exists(), "scored already: the rotation is evaluated once"
    df = pd.read_csv(OUT / "features.csv")
    v2 = apply_split(df, "v2")
    y_all, g_all = df["class"].values, v2.group.values
    choice = json.load(open(RES / "rotation_ctx_choice.json"))
    models = {"Improved MobileNetV2 (main)": lambda t: ("rot", [MNV2["main"]]),
              "Ablation: without handcrafted features": lambda t: ("rot", [MNV2["ablation_nohc"]]),
              "Context ensemble (nested selection)": lambda t: ("final", choice[str(t)]["chosen"]),
              "Crop-only ensemble": lambda t: ("final", CROP_ONLY)}
    idx = np.concatenate([np.flatnonzero(v2.fold.values == t) for t in TURNS])
    assert np.array_equal(np.sort(idx), np.arange(len(df)))
    turn_of = v2.fold.values[idx]
    probs = {}
    for label, spec in models.items():
        parts = []
        for t in TURNS:
            phase, names = spec(t)
            parts.append(outer_probs(phase, names, t, np.flatnonzero(v2.fold.values == t)))
        probs[label] = np.concatenate(parts, 1)  # (seeds, N, C), rows in `idx` order
    y, groups = y_all[idx], g_all[idx]
    rows, per_turn, preds = [], [], {}
    for label, sp in probs.items():
        per_seed = sp.argmax(2)
        preds[label] = per_seed
        ms = [metrics(y, p) for p in per_seed]
        mean = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
        sd = {f"{k}_sd": round(float(np.std([m[k] for m in ms], ddof=1)), 4)
              for k in ("accuracy", "macro_f1", "weighted_f1")}
        rows.append({"model": label, "kind": "pooled, mean of 5 seeds", **mean, **sd,
                     **photo_ci(y, per_seed, groups)})
        ens = sp.mean(0).argmax(1)
        rows.append({"model": label + " [5-seed ensemble]", "kind": "pooled",
                     **{k: round(float(v), 4) for k, v in metrics(y, ens).items()}, **photo_ci(y, ens[None], groups)})
        for t in TURNS:
            m = turn_of == t
            mt = [metrics(y[m], p[m]) for p in per_seed]
            per_turn.append({"model": label, "turn": t, "lesions": int(m.sum()),
                             **{k: round(float(np.mean([x[k] for x in mt])), 4)
                                for k in ("accuracy", "macro_f1", "weighted_f1")}})
    cmp = {}
    for a, b in (("Ablation: without handcrafted features", "Improved MobileNetV2 (main)"),
                 ("Improved MobileNetV2 (main)", "Context ensemble (nested selection)"),
                 ("Crop-only ensemble", "Context ensemble (nested selection)")):
        cmp[f"{b} vs {a}"] = {**cluster_bootstrap(y, preds[a], preds[b], groups),
                              "mcnemar_seed42": mcnemar_test(y, preds[a][0], preds[b][0])}
    res = pd.DataFrame(rows)
    res.to_csv(RES / "rotation_models.csv", index=False)
    pd.DataFrame(per_turn).to_csv(RES / "rotation_per_turn.csv", index=False)
    json.dump({"members_per_turn": {t: choice[str(t)]["chosen"] for t in map(str, TURNS)},
               "gwo_per_turn": {t: json.load(open(gwo_file(t)))["selected"] for t in TURNS},
               "comparisons (delta = first - second)": cmp}, open(out_f, "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 50):
        print(res[["model", "kind", "accuracy", "macro_f1", "weighted_f1", "accuracy_ci95", "macro_f1_ci95"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
        print(pd.DataFrame(per_turn).to_string(index=False))
    print(json.dumps(json.load(open(out_f)), indent=1))


if __name__ == "__main__":
    {"check": check, "gwo": gwo, "ctx": ctx, "mnv2": mnv2, "evaluate": evaluate}[sys.argv[1]]()
