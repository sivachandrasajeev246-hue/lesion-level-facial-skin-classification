"""Step 14: one-time evaluation of the pre-registered final models on the test fold (0).

Requires outputs/results/final_preregistration.json (written BEFORE this script first runs; it is never
edited afterwards). Each final model is an ensemble of members x 5 seeds; members are s13 context configs
("ctx:<name>") or s12 crop configs ("ft:<name>"), each trained on folds 1-4 with early stopping on a grouped
validation split drawn from those folds.

  python s14_final.py train      train every member x seed in final mode (resumable, checkpointed)
  python s14_final.py evaluate   metrics, per-class F1, significance vs the paper baselines, subgroups
"""
import json
import sys

import numpy as np
import pandas as pd

from ckpt import CKPT
from common import CLASSES, OUT, SEEDS
from s04_models import RES, Data, cluster_bootstrap, mcnemar_test, metrics, run, subgroup_table

PREREG = RES / "final_preregistration.json"


def member_dir(member):
    kind, name = member.split(":")
    hits = sorted((CKPT / "final").glob(f"{name}__*"))
    assert len(hits) == 1, f"expected one final folder for {member}, found {hits}"
    return hits[0]


def train(prereg):
    df = pd.read_csv(OUT / "features.csv")
    for model in prereg["models"].values():
        for member in model["members"]:
            kind, name = member.split(":")
            for seed in SEEDS:
                if kind == "ctx":
                    import s13_context as S
                    S.run_one(name, S.CONFIGS[name], df, "final", 0, seed)
                else:
                    import s12_configs
                    import s12_train
                    s12_train.run_one(name, s12_configs.CONFIGS[name], df, "final", 0, seed, "final")


def seed_probs(member):
    """-> eval_idx, array (seeds, N_test, C) of test probabilities."""
    d = member_dir(member)
    zs = [np.load(d / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in SEEDS]
    return zs[0]["eval_idx"], np.stack([z["eval_probs"] for z in zs])


def evaluate(prereg):
    D = Data()
    y_te = D.y[D.te]
    groups = D.df.loc[D.te, "group"].values
    te_idx = np.flatnonzero(D.te)
    # baselines: the paper's frozen MobileNetV2 + GWO-PSO model (s04 Full) and the tweaked T1-T5 model (s06)
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    _, frozen = run(D, "Full (frozen, paper)", "fusion", "mobilenetv2", sel, keep_preds=True)
    tw = np.load(RES / "tweaks_preds.npz")
    tweaked = np.stack([tw[f"T1-T5 + flip TTA (final)|{s}"] for s in SEEDS])
    preds = {"Paper model, frozen (Table 8 Full)": frozen, "Paper model + T1-T5 (s06)": tweaked}
    rows = []
    for label, P in preds.items():
        ms = [metrics(y_te, p) for p in P]
        rows.append({"model": label, "kind": "baseline",
                     **{k: round(np.mean([m[k] for m in ms]), 4) for k in ms[0]},
                     "macro_f1_std": round(np.std([m["macro_f1"] for m in ms], ddof=1), 4)})
    sig = {}
    for label, model in prereg["models"].items():
        per_member = []
        for member in model["members"]:
            idx, sp = seed_probs(member)
            assert np.array_equal(idx, te_idx)
            per_member.append(sp)
        sp = np.mean(per_member, 0)                      # (seeds, N, C): member-averaged, per seed
        ens = sp.mean(0).argmax(1)                       # full ensemble over seeds too
        per_seed = sp.argmax(2)
        ms = [metrics(y_te, p) for p in per_seed]
        me = metrics(y_te, ens)
        rows.append({"model": label, "kind": model["arm"] + " (mean of 5 seeds)",
                     **{k: round(np.mean([m[k] for m in ms]), 4) for k in ms[0]},
                     "macro_f1_std": round(np.std([m["macro_f1"] for m in ms], ddof=1), 4)})
        rows.append({"model": label + " [5-seed ensemble]", "kind": model["arm"],
                     **{k: round(v, 4) for k, v in me.items()}})
        preds[label] = per_seed
        for base in ("Paper model, frozen (Table 8 Full)", "Paper model + T1-T5 (s06)"):
            sig[f"{label} vs {base}"] = {**cluster_bootstrap(y_te, preds[base], per_seed, groups),
                                         "mcnemar_seed42": mcnemar_test(y_te, preds[base][0], per_seed[0])}
    res = pd.DataFrame(rows)
    res.to_csv(RES / "final_models.csv", index=False)
    json.dump(sig, open(RES / "final_significance.json", "w"), indent=2)
    subgroup_table(D, preds).to_csv(RES / "final_subgroups.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(res[["model", "kind", "accuracy", "macro_f1", "macro_f1_std", "weighted_f1"]
                  + [f"f1_{c}" for c in CLASSES]].to_string(index=False))
    print(json.dumps(sig, indent=1))


def main():
    assert PREREG.exists(), "write outputs/results/final_preregistration.json first"
    prereg = json.load(open(PREREG))
    {"train": train, "evaluate": evaluate}[sys.argv[1]](prereg)


if __name__ == "__main__":
    main()
