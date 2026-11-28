"""Step 11 (Phase 1 screening): which inputs help? Frozen embeddings + logistic regression, scored by
out-of-fold macro-F1 on the grouped training folds 1-4 (fold 0 = test is never used).

  python s11_screen.py embed     cache frozen embeddings for every (backbone, image input)
  python s11_screen.py screen    score the input grid -> outputs/results/screen_phase1.csv
"""
import json
import sys

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import EMB, OUT
from s04_models import RES, metrics

CACHE = OUT / "cache"
BB = {"mobilenetv2": "mobilenetv2_100.ra_in1k", "convnext_tiny": "convnext_tiny.fb_in1k",
      "dinov2_s": "vit_small_patch14_dinov2.lvd142m", "dinov2_b": "vit_base_patch14_dinov2.lvd142m"}
IMAGES = {"tight13": OUT / "crops224_ctx.npy", "ctx25": CACHE / "ctx25.npy", "sog_t13": CACHE / "sog_t13.npy"}
MASKS = {"tight13": CACHE / "mask_t13.npy", "ctx25": CACHE / "mask_ctx25.npy"}


@torch.no_grad()
def embed():
    dev = "cuda"
    for name, tid in BB.items():
        kw = {"img_size": 224} if "dinov2" in name else {}
        model = timm.create_model(tid, pretrained=True, num_classes=0, **kw).eval().to(dev)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        for inp, path in IMAGES.items():
            out_g, out_m = EMB / f"{name}__{inp}.npy", EMB / f"{name}__{inp}_maskpool.npy"
            if out_g.exists() and (out_m.exists() or inp not in MASKS):
                continue
            X = np.load(path, mmap_mode="r")
            M = np.load(MASKS[inp], mmap_mode="r") if inp in MASKS else None
            g_all, m_all = [], []
            for s in range(0, len(X), 128):
                x = torch.from_numpy(np.ascontiguousarray(X[s:s + 128])).to(dev).permute(0, 3, 1, 2).contiguous()
                x = (x.float() / 255 - mean) / std
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = model.forward_features(x)
                f = f.float()
                if f.dim() == 3:  # ViT tokens -> (N, C, h, w) patch grid
                    n_p = f.shape[1] - model.num_prefix_tokens
                    side = int(n_p ** 0.5)
                    pooled = model.forward_head(f, pre_logits=True)
                    f = f[:, model.num_prefix_tokens:].transpose(1, 2).reshape(len(f), -1, side, side)
                else:
                    pooled = model.forward_head(f, pre_logits=True)
                g_all.append(pooled.cpu().numpy())
                if M is not None:
                    m = torch.from_numpy(np.ascontiguousarray(M[s:s + 128])).to(dev).permute(0, 3, 1, 2).float() / 255
                    m = F.adaptive_avg_pool2d(m, f.shape[-2:])
                    m_all.append(((f * m).sum((2, 3)) / m.sum((2, 3)).clamp_min(1e-3)).cpu().numpy())
            np.save(out_g, np.concatenate(g_all).astype(np.float32))
            if M is not None:
                np.save(out_m, np.concatenate(m_all).astype(np.float32))
            print(name, inp, "saved", flush=True)
        del model
        torch.cuda.empty_cache()


def _fold(X, y, f, k, sample_w, C):
    tr, ev = (f != 0) & (f != k), f == k
    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(max_iter=2000, C=C)
    lr.fit(sc.transform(X[tr]), y[tr], sample_weight=None if sample_w is None else sample_w[tr])
    return ev, lr.predict(sc.transform(X[ev]))


def oof_score(X, y, f, sample_w=None, C=0.5):
    from joblib import Parallel, delayed
    pred = np.zeros(len(y), int)
    for ev, p in Parallel(n_jobs=4)(delayed(_fold)(X, y, f, k, sample_w, C) for k in (1, 2, 3, 4)):
        pred[ev] = p
    dev = f != 0
    return metrics(y[dev], pred[dev])


def screen():
    df = pd.read_csv(OUT / "features.csv")
    F2 = pd.read_csv(OUT / "features_v2.csv")
    groups = json.load(open(OUT / "features_v2_groups.json"))
    y, f = df["class"].values, df["fold"].values
    g = df["group"].values
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    gw = 1.0 / cnt[inv]
    E = lambda n: np.load(EMB / f"{n}.npy")
    tab = lambda names: F2[[c for n in names for c in groups[n]]].values.astype(np.float32) if names else None
    out_f = RES / "screen_phase1.csv"
    rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
    done = {(r["backbone"], r["image"], r["tabular"], r["weighting"]) for r in rows}

    def add(bb, image, tabular, weighting, X):
        if (bb, image, tabular, weighting) in done:
            return
        m = oof_score(X, y, f, gw if weighting == "group" else None)
        rows.append({"backbone": bb, "image": image, "tabular": tabular, "weighting": weighting,
                     "dim": X.shape[1], **{k: round(v, 4) for k, v in m.items()}})
        pd.DataFrame(rows).to_csv(out_f, index=False)
        print(f"{bb:14s} {image:22s} {tabular:30s} {weighting:6s} mF1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f}",
              flush=True)

    # 1) tabular only
    for t in [["gwo"], ["geom"], ["gwo", "geom"], ["gwo", "geom", "shape"], ["gwo", "geom", "shape", "contrast"],
              ["gwo", "geom", "shape", "contrast", "sog"]]:
        add("none", "none", "+".join(t), "none", tab(t))
    # 2) image inputs x tabular sets per backbone
    tabsets = [[], ["gwo"], ["gwo", "geom"], ["gwo", "geom", "shape", "contrast"],
               ["gwo", "geom", "shape", "contrast", "sog"]]
    for bb in BB:
        images = {"tight": E(bb) if (EMB / f"{bb}.npy").exists() else None,
                  "tight13": E(f"{bb}__tight13"), "ctx25": E(f"{bb}__ctx25"), "sog_t13": E(f"{bb}__sog_t13"),
                  "tight13+maskpool": np.hstack([E(f"{bb}__tight13"), E(f"{bb}__tight13_maskpool")]),
                  "dual(tight13+ctx25)": np.hstack([E(f"{bb}__tight13"), E(f"{bb}__ctx25")])}
        for image, Xi in images.items():
            if Xi is None:
                continue
            for t in (tabsets if image in ("tight13", "dual(tight13+ctx25)") else [[], ["gwo", "geom"]]):
                X = Xi if not t else np.hstack([Xi, tab(t)])
                add(bb, image, "+".join(t) or "none", "none", X)
        best_t = ["gwo", "geom", "shape", "contrast"]
        add(bb, "dual(tight13+ctx25)", "+".join(best_t), "group",
            np.hstack([images["dual(tight13+ctx25)"], tab(best_t)]))
    # 3) context arm: + photo-context stats and full-image embedding (no labels of other ROIs used)
    full = EMB / "mobilenetv2_fullimage.npy"
    for bb in BB:
        base = np.hstack([E(f"{bb}__tight13"), E(f"{bb}__ctx25"), tab(["gwo", "geom", "shape", "contrast"])])
        add(bb, "dual", "core+photoctx", "none", np.hstack([base, tab(["photoctx"])]))
        add(bb, "dual+fullimg(mnv2)", "core+photoctx", "none", np.hstack([base, tab(["photoctx"]), np.load(full)]))


if __name__ == "__main__":
    {"embed": embed, "screen": screen}[sys.argv[1]]()
