"""Step 15: score seed- and model-ensembles on CV out-of-fold predictions (folds 1-4; test never used).

An ensemble member is "<phase>/<experiment folder>"; its probabilities are averaged over every seed found per
fold, then members are averaged. Nested per-class bias tuning as in s12_summary.

  python s15_ensemble.py                -> outputs/results/screen_ensembles.csv
"""
import numpy as np
import pandas as pd

from ckpt import CKPT
from common import OUT
from s04_models import RES, metrics
from s12_summary import tune_bias


def member_probs(path, fold):
    runs = sorted((CKPT / path / f"cv_{fold}").glob("seed_*/preds_eval.npz"))
    if not runs:
        return None, None, 0
    zs = [np.load(r) for r in runs]
    return zs[0]["eval_idx"], np.mean([z["eval_probs"] for z in zs], 0), len(zs)


def score(members, y):
    idx_all, probs_all, fold_of, nseeds = [], [], [], []
    for k in (1, 2, 3, 4):
        got = [member_probs(m, k) for m in members]
        if any(g[0] is None for g in got):
            return None
        idx_all.append(got[0][0])
        probs_all.append(np.mean([g[1] for g in got], 0))
        fold_of.append(np.full(len(got[0][0]), k))
        nseeds.append(min(g[2] for g in got))
    idx, probs, fold_of = np.concatenate(idx_all), np.concatenate(probs_all), np.concatenate(fold_of)
    m = metrics(y[idx], probs.argmax(1))
    logp, tuned = np.log(probs + 1e-9), np.zeros(len(idx), int)
    for k in (1, 2, 3, 4):
        fit, app = fold_of != k, fold_of == k
        tuned[app] = (logp[app] + tune_bias(logp[fit], y[idx][fit])).argmax(1)
    mt = metrics(y[idx], tuned)
    return {"seeds": min(nseeds), "oof_acc": round(m["accuracy"], 4), "oof_mF1": round(m["macro_f1"], 4),
            "oof_mF1_biastuned": round(mt["macro_f1"], 4), "oof_acc_biastuned": round(mt["accuracy"], 4),
            **{k: round(v, 3) for k, v in m.items() if k.startswith("f1_")}}


def main():
    y = pd.read_csv(OUT / "features.csv")["class"].values
    exps = {p.parent.name + "/" + p.name: p for p in sorted(CKPT.glob("p2*/*__*"))}
    rows = []
    for name in exps:  # every single experiment (all its seeds averaged)
        r = score([name], y)
        if r:
            rows.append({"ensemble": name, **r})
    combos = {  # model ensembles of interest (members must all exist)
        "ctx: dinov2_s-sog + convnext": ["ctx_set_s_sog", "ctx_set_cnx"],
        "ctx: dinov2_s-sog + convnext + dinov2_s-l3": ["ctx_set_s_sog", "ctx_set_cnx", "ctx_set_s_l3"],
        "ctx: all set variants": ["ctx_set_s_sog", "ctx_set_cnx", "ctx_set_s_l3", "ctx_set", "ctx_set_b"],
        "crop-only: noctx dinov2_s + noctx s+cnx": ["ctx_noctx", "ctx_noctx_s_cnx"],
    }
    by_short = {n.split("/")[1].split("__")[0]: n for n in exps}
    for label, short in combos.items():
        if all(s in by_short for s in short):
            r = score([by_short[s] for s in short], y)
            if r:
                rows.append({"ensemble": label, **r})
    df = pd.DataFrame(rows).sort_values("oof_mF1", ascending=False)
    df.to_csv(RES / "screen_ensembles.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
