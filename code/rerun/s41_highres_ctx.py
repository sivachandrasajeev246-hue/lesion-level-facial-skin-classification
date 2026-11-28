"""Step 41: does a 448 px input help the best context ensemble? CV only (folds 1-4); the test fold is never scored.

The best ensemble on duplicate-free CV (s40: DINOv2-B + DINOv2-S/SoG set transformers) uses frozen embeddings of
224 px crops. Photos are 640 x 640 and the median lesion is 30 px, so a crop is already upsampled ~7x; 448 px adds
no pixels but gives the ViT 4x more patches per lesion. Same windows (s10 win13 / win25), same pooling as s11.

  python s41_highres_ctx.py embed    448 px embeddings for dinov2_s / dinov2_b (tight13, ctx25), all rows
  python s41_highres_ctx.py cv       pre-register, then the 448 members x 4 folds x 5 seeds
  python s41_highres_ctx.py compare  -> results/screen_highres_ctx.csv, highres_ctx_decision.json
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch

from common import EMB, OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap
from s10_inputs import win13, win25
from s11_screen import BB
from s15_ensemble import score

RES_PX = 448
BACKBONES = ["dinov2_s", "dinov2_b"]
INPUTS = {"tight13": win13, "ctx25": win25}
PAIR_224 = ["v2_ctx_set_b", "v2_ctx_set_s_sog"]
PAIR_448 = ["v2_ctx_set_b_448", "v2_ctx_set_s_sog_448"]
PREREG_FILE = RES / "prereg_highres_ctx.json"
PREREG = {
    "written": "2026-11-04, before any 448 px embedding or CV run",
    "question": "does a 448 px input improve the s40 re-selected context ensemble (DINOv2-B + DINOv2-S/SoG)?",
    "change": "only the crop resolution of the frozen embeddings (224 -> 448); windows, pooling, set transformer, "
              "tabular features, seeds and training settings unchanged",
    "data": "split v2 CV folds 1-4, 5 seeds; fold_v2 0 (test) is never scored in this step",
    "metric": "pooled out-of-fold macro-F1 of the 2-member ensemble (s15_ensemble.score); photo-bootstrap 95% CI "
              "of the 448 - 224 difference (s04.cluster_bootstrap, 2000 resamples)",
    "rule": "adopt 448 px only if the difference is >= +0.01 AND the 95% CI lower bound is > 0; otherwise drop it",
    "after": "no test-fold evaluation in this step; whether to report CV only or open the test fold is decided "
             "by the user after seeing this result",
}


@torch.no_grad()
def embed():
    import timm
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    df = pd.read_csv(OUT / "features.csv")
    dev = "cuda"
    for name in BACKBONES:
        outs = {inp: EMB / f"{name}__{inp}_{RES_PX}.npy" for inp in INPUTS}
        if all(p.exists() for p in outs.values()):
            continue
        model = timm.create_model(BB[name], pretrained=True, num_classes=0, img_size=RES_PX).eval().to(dev)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        feats = {inp: np.zeros((len(df), model.num_features), np.float32) for inp in INPUTS}
        for n, (path, grp) in enumerate(df.groupby("image_path", sort=False)):
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            for inp, win in INPUTS.items():
                crops = []
                for r in grp.itertuples():
                    x1, y1, x2, y2 = win(r, h, w)
                    crops.append(cv2.resize(img[y1:y2, x1:x2], (RES_PX, RES_PX), interpolation=cv2.INTER_LINEAR))
                X = np.stack(crops)
                for s in range(0, len(X), 32):
                    x = torch.from_numpy(X[s:s + 32]).to(dev).permute(0, 3, 1, 2).contiguous()
                    x = (x.float() / 255 - mean) / std
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        f = model.forward_features(x)
                    feats[inp][grp.index.values[s:s + 32]] = model.forward_head(f.float(), pre_logits=True).cpu().numpy()
            if n % 250 == 0:
                print(f"  {name}: photo {n}", flush=True)
        for inp, p in outs.items():
            np.save(p, feats[inp])
        print(f"{name} saved", flush=True)
        del model
        torch.cuda.empty_cache()


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def cv():
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    import s13_context as S
    df = pd.read_csv(OUT / "features.csv")
    for name in PAIR_448:
        for fold in (1, 2, 3, 4):
            for seed in SEEDS:
                S.run_one(name, S.CONFIGS[name], df, "cv", fold, seed)


def compare():
    check_prereg()
    from s15_ensemble import member_probs
    from s40_ctx_v2_reselect import folder
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y, groups = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))
    paths = {n: folder(n) for n in PAIR_224 + PAIR_448}
    from ckpt import CKPT
    for p in paths.values():  # leak guard: no CV run evaluated or validated on a test row
        for f in (CKPT / p).glob("cv_*/seed_*/preds_eval.npz"):
            z = np.load(f)
            assert not test_rows & set(z["eval_idx"]) and not test_rows & set(z["val_idx"]), f
    rows = []
    for label, members in [(n, [n]) for n in PAIR_224 + PAIR_448] + [("pair 224", PAIR_224), ("pair 448", PAIR_448)]:
        rows.append({"model": label, **score([paths[m] for m in members], y)})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_highres_ctx.csv", index=False)

    def oof(members):
        idx, probs = [], []
        for k in (1, 2, 3, 4):
            got = [member_probs(paths[m], k) for m in members]
            assert not test_rows & set(got[0][0]), "a test row was scored"
            idx.append(got[0][0])
            probs.append(np.mean([g[1] for g in got], 0))
        idx = np.concatenate(idx)
        o = np.argsort(idx)
        return idx[o], np.concatenate(probs).argmax(1)[o]

    i224, p224 = oof(PAIR_224)
    i448, p448 = oof(PAIR_448)
    assert np.array_equal(i224, i448)
    boot = cluster_bootstrap(y[i224], p224[None], p448[None], groups[i224])
    adopt = boot["delta_macro_f1"] >= 0.01 and boot["ci95_low"] > 0
    out = {"delta_448_minus_224": boot, "adopt_448": bool(adopt)}
    json.dump(out, open(RES / "highres_ctx_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res[["model", "seeds", "oof_acc", "oof_mF1", "oof_mF1_biastuned"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"embed": embed, "cv": cv, "compare": compare}[sys.argv[1]]()
