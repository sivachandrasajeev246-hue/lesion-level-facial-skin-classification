"""Step 34: stronger-backbone baselines on the split-v2 test fold (reviewer 2: "comparison with stronger contemporary
architectures"). A SECOND, post-hoc test evaluation: the s22 test results (first and only earlier test use) were seen
before this was planned. Every model below is a fixed baseline, listed here before any of them was trained in final
mode or scored on the test fold, and every one is reported - none is selected on test.

Each config is retrained on CV folds 1-4 (s12 `final` mode) with 3 seeds and scored once on test fold 0, then compared
with the s22 main model (same 3 seeds) and the paper model + T1-T5.

  python s34_test_backbones.py train      (resumable)
  python s34_test_backbones.py evaluate   results/test_backbones_{models,subgroups}.csv, test_backbones_significance.json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import OUT, SEEDS
from s04_models import RES, cluster_bootstrap, mcnemar_test, metrics, subgroup_table
from s14_final import member_dir
from s22_final_v2 import BASE_PREDS, TWEAKED, data_v2

PREREG_FILE = RES / "test_backbones_preregistration.json"
S3 = SEEDS[:3]
MAIN = "Improved MobileNetV2 (main, s22)"
PREREG = {
    "written": "2026-10-30, before any of these configs was trained in final mode or scored on the test fold",
    "evaluation": "second, post-hoc use of the split-v2 test fold (fold_v2 0); first use = s22 (2026-10-29)",
    "seeds": S3,
    "reference": {MAIN: "ft:v2_mnv2_dual (s22 final runs, same 3 seeds)", "baseline": TWEAKED},
    "models": {
        "ConvNeXt-T + features": "bb_convnext", "ConvNeXt-T, no features": "bb_convnext_nohc",
        "Swin-T + features": "bb_swin", "Swin-T, no features": "bb_swin_nohc",
        "DINOv2-S + features": "bb_dinov2", "DINOv2-S, no features": "bb_dinov2_nohc",
        "EfficientNet-B0 + features": "bb_effb0", "EfficientNet-B0, no features": "bb_effb0_nohc",
    },
    "comparisons": "every model vs the main model and vs the paper model + T1-T5 (photo-cluster bootstrap, McNemar)",
    "rule": "all models reported; no test-based selection; CV results (screen_backbones.csv) decide any later choice",
}


def check_prereg():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    assert json.load(open(PREREG_FILE)) == json.loads(json.dumps(PREREG)), "pre-registration changed after writing"


def train():
    check_prereg()
    import s12_configs
    import s12_train
    df = pd.read_csv(OUT / "features.csv")
    for name in PREREG["models"].values():
        for seed in S3:
            s12_train.run_one(name, s12_configs.CONFIGS[name], df, "final", 0, seed, "final")


def test_probs(member, te_idx):
    zs = [np.load(member_dir(member) / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in S3]
    assert all(np.array_equal(z["eval_idx"], te_idx) for z in zs)
    return np.stack([z["eval_probs"] for z in zs])  # (seeds, N, C)


def evaluate():
    check_prereg()
    D = data_v2()
    y_te, te_idx = D.y[D.te], np.flatnonzero(D.te)
    groups = D.df.loc[D.te, "group"].values
    bp = np.load(BASE_PREDS)
    probs = {MAIN: test_probs("ft:v2_mnv2_dual", te_idx)}
    probs.update({label: test_probs(f"ft:{name}", te_idx) for label, name in PREREG["models"].items()})
    preds = {TWEAKED: np.stack([bp[f"{TWEAKED}|{s}"] for s in S3]), **{k: p.argmax(2) for k, p in probs.items()}}
    rows = []
    for label, P in preds.items():
        ms = [metrics(y_te, p) for p in P]
        rows.append({"model": label, "kind": "mean of 3 seeds",
                     **{k: round(np.mean([m[k] for m in ms]), 4) for k in ms[0]},
                     "macro_f1_std": round(np.std([m["macro_f1"] for m in ms], ddof=1), 4)})
        if label in probs:
            rows.append({"model": label + " [3-seed ensemble]", "kind": "ensemble",
                         **{k: round(v, 4) for k, v in metrics(y_te, probs[label].mean(0).argmax(1)).items()}})
    sig = {f"{a} vs {b}": {**cluster_bootstrap(y_te, preds[b], preds[a], groups),
                           "mcnemar_seed42": mcnemar_test(y_te, preds[b][0], preds[a][0])}
           for a in PREREG["models"] for b in (MAIN, TWEAKED)}
    res = pd.DataFrame(rows)
    res.to_csv(RES / "test_backbones_models.csv", index=False)
    json.dump(sig, open(RES / "test_backbones_significance.json", "w"), indent=2)
    subgroup_table(D, preds).to_csv(RES / "test_backbones_subgroups.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 50):
        print(res[["model", "kind", "accuracy", "macro_f1", "macro_f1_std"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    print(json.dumps(sig, indent=1))


if __name__ == "__main__":
    {"train": train, "evaluate": evaluate}[sys.argv[1]]()
