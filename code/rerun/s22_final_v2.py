"""Step 22: the pre-registered final models and paper baselines, retrained once on the duplicate-safe split v2
(s19) and evaluated once on its test fold (111 photos / 2,814 ROIs, a subset of the v1 test fold).

Same members as s14 (final_preregistration.json); changes fixed before any v2 test result was seen:
  - split v2 for every model (incl. the frozen and T1-T5 baselines);
  - colour augmentation on the main model (s21 CV screen: +0.005 mF1, harmless);
  - main model = improved MobileNetV2 (user decision, 2026-10-29); its no-handcrafted-features counterpart and the
    frozen CNN-only model are added as pre-registered fusion ablations.
The GWO-PSO feature subset was selected on v1 training data, which lies inside the v2 training folds (v2 test is a
subset of v1 test), so it never saw the v2 test set.

  python s22_final_v2.py train      every member x 5 seeds + baselines (resumable)
  python s22_final_v2.py evaluate   results/final_v2_{models,subgroups}.csv, final_v2_significance.json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import OUT, SEEDS, apply_split, train_test_masks
from s04_models import RES, Data, cluster_bootstrap, mcnemar_test, metrics, run, subgroup_table
from s14_final import member_dir

PREREG_FILE = RES / "final_v2_preregistration.json"
BASE_PREDS = RES / "final_v2_baseline_preds.npz"
PREREG = {
    "written": "2026-10-29, before any split-v2 final training or v2 test evaluation",
    "split": "v2 (outputs/split_v2.csv); test = fold_v2 0",
    "seeds": "common.SEEDS (5)",
    "main_model": "Improved MobileNetV2",
    "models": {
        "Improved MobileNetV2 (main): FT, dual crop + core features + LA + group-w + colour aug": {
            "arm": "crop-only (paper backbone)", "members": ["ft:v2_mnv2_dual"]},
        "Context ensemble (set transformer; DINOv2-S+SoG, ConvNeXt-T, DINOv2-S 3-layer)": {
            "arm": "context", "members": ["ctx:v2_ctx_set_s_sog", "ctx:v2_ctx_set_cnx", "ctx:v2_ctx_set_s_l3"]},
        "Crop-only ensemble (frozen DINOv2-S / DINOv2-S+ConvNeXt-T MLP)": {
            "arm": "crop-only", "members": ["ctx:v2_ctx_noctx", "ctx:v2_ctx_noctx_s_cnx"]},
        "Ablation: improved MobileNetV2 without handcrafted features": {
            "arm": "ablation", "members": ["ft:v2_mnv2_dual_nohc"]},
    },
    "baselines": ["Paper model, frozen (Full)", "Paper model, frozen CNN-only (A1)", "Paper model + T1-T5"],
    "comparisons": [
        ["Improved MobileNetV2 (main): FT, dual crop + core features + LA + group-w + colour aug",
         "Ablation: improved MobileNetV2 without handcrafted features"],
        ["Paper model, frozen (Full)", "Paper model, frozen CNN-only (A1)"],
    ],
}
FROZEN, A1, TWEAKED = PREREG["baselines"]


def data_v2():
    D = Data()
    D.df = apply_split(D.df, "v2")
    D.tr, D.te = train_test_masks(D.df)
    return D


def train_baselines():
    """Frozen heads (s04) and the T1-T5 fine-tune (s06) on split v2 -> BASE_PREDS (argmax per seed)."""
    preds = dict(np.load(BASE_PREDS)) if BASE_PREDS.exists() else {}
    D = data_v2()
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    for label, kind in ((FROZEN, "fusion"), (A1, "cnn")):
        if f"{label}|{SEEDS[-1]}" not in preds:
            _, P = run(D, label, kind, "mobilenetv2", sel, keep_preds=True)
            preds.update({f"{label}|{s}": p for s, p in zip(SEEDS, P)})
            np.savez(BASE_PREDS, **preds)
    import s06_tweaks as S6
    crops = S6.load_context_crops(D.df)
    for seed in SEEDS:  # T1-T4 + context margin, evaluated with flip TTA (= T5), as in s06
        if f"{TWEAKED}|{seed}" in preds:
            continue
        print(f"{TWEAKED} seed {seed}", flush=True)
        _, p_tta = S6.run(crops, D.df, D.tr, D.te, sel, True, True, True, seed)
        preds[f"{TWEAKED}|{seed}"] = p_tta
        np.savez(BASE_PREDS, **preds)


def train():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"
    train_baselines()
    df = pd.read_csv(OUT / "features.csv")
    members = [m for model in PREREG["models"].values() for m in model["members"]]
    for member in sorted(members, key=lambda m: m.startswith("ft:")):  # fast frozen-embedding members first
        kind, name = member.split(":")
        for seed in SEEDS:
            if kind == "ctx":
                import s13_context as S
                S.run_one(name, S.CONFIGS[name], df, "final", 0, seed)
            else:
                import s12_configs
                import s12_train
                s12_train.run_one(name, s12_configs.CONFIGS[name], df, "final", 0, seed, "final")


def evaluate():
    assert json.load(open(PREREG_FILE)) == PREREG
    D = data_v2()
    y_te = D.y[D.te]
    groups = D.df.loc[D.te, "group"].values
    te_idx = np.flatnonzero(D.te)
    bp = np.load(BASE_PREDS)
    preds = {b: np.stack([bp[f"{b}|{s}"] for s in SEEDS]) for b in PREREG["baselines"]}
    rows = []
    for label, P in preds.items():
        ms = [metrics(y_te, p) for p in P]
        rows.append({"model": label, "kind": "baseline", **{k: round(np.mean([m[k] for m in ms]), 4) for k in ms[0]},
                     "macro_f1_std": round(np.std([m["macro_f1"] for m in ms], ddof=1), 4)})
    for label, model in PREREG["models"].items():
        per_member = []
        for member in model["members"]:
            d = member_dir(member)
            zs = [np.load(d / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in SEEDS]
            assert all(np.array_equal(z["eval_idx"], te_idx) for z in zs)
            per_member.append(np.stack([z["eval_probs"] for z in zs]))
        sp = np.mean(per_member, 0)  # (seeds, N, C)
        per_seed = sp.argmax(2)
        ms = [metrics(y_te, p) for p in per_seed]
        rows.append({"model": label, "kind": model["arm"] + " (mean of 5 seeds)",
                     **{k: round(np.mean([m[k] for m in ms]), 4) for k in ms[0]},
                     "macro_f1_std": round(np.std([m["macro_f1"] for m in ms], ddof=1), 4)})
        rows.append({"model": label + " [5-seed ensemble]", "kind": model["arm"],
                     **{k: round(v, 4) for k, v in metrics(y_te, sp.mean(0).argmax(1)).items()}})
        preds[label] = per_seed
    sig = {}
    pairs = [(m, b) for m in PREREG["models"] if not m.startswith("Ablation") for b in (FROZEN, TWEAKED)]
    for a, b in pairs + [tuple(c) for c in PREREG["comparisons"]]:
        sig[f"{a} vs {b}"] = {**cluster_bootstrap(y_te, preds[b], preds[a], groups),
                              "mcnemar_seed42": mcnemar_test(y_te, preds[b][0], preds[a][0])}
    res = pd.DataFrame(rows)
    res.to_csv(RES / "final_v2_models.csv", index=False)
    json.dump(sig, open(RES / "final_v2_significance.json", "w"), indent=2)
    subgroup_table(D, preds).to_csv(RES / "final_v2_subgroups.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(res[["model", "kind", "accuracy", "macro_f1", "macro_f1_std"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    print(json.dumps(sig, indent=1))


if __name__ == "__main__":
    {"train": train, "evaluate": evaluate}[sys.argv[1]]()
