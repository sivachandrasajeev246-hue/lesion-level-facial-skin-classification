"""Step 13 (context arm, plan 2.6b): set transformer over all ROIs of a photo.

Each ROI becomes a token: [frozen crop embeddings + tabular features] -> MLP; optionally the photo's
full-image embedding is added to every token; a 2-layer transformer lets ROIs of the same photo
exchange information (no labels of other ROIs are ever used). 'noctx' drops the transformer and
full-image token, so the comparison isolates the context gain.

  python s13_context.py <config> [cv|final] [folds/seeds...]
Checkpoints via ckpt.RunDir (phase p2ctx / final), early stopping on a grouped validation split.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

import trainutil as T
from ckpt import RunDir
from common import EMB, NUM_CLASSES, OUT, SEEDS, apply_split

CONFIGS = {
    "ctx_noctx": dict(context=False),
    "ctx_set": dict(context=True),
    "ctx_set_full": dict(context=True, full_image=True),
    "ctx_set_b": dict(backbone="dinov2_b"),
    "ctx_set_cnx": dict(backbone="convnext_tiny"),
    "ctx_set_s_cnx": dict(backbone=["dinov2_s", "convnext_tiny"]),
    "ctx_noctx_s_cnx": dict(backbone=["dinov2_s", "convnext_tiny"], context=False),
    "ctx_set_s_l3": dict(layers=3, d=192),
    "ctx_set_s_sog": dict(tabular=["gwo", "geom", "shape", "contrast", "sog"]),
}
# s22: the pre-registered final members, retrained on the duplicate-safe split v2
CONFIGS.update({f"v2_{k}": dict(CONFIGS[k], split="v2")
                for k in ["ctx_set_s_sog", "ctx_set_cnx", "ctx_set_s_l3", "ctx_noctx", "ctx_noctx_s_cnx"]})
# s40: the remaining context candidates on split v2, for re-selecting the members on duplicate-free CV
CONFIGS.update({f"v2_{k}": dict(CONFIGS[k], split="v2")
                for k in ["ctx_set", "ctx_set_full", "ctx_set_b", "ctx_set_s_cnx"]})
# s41: the s40 re-selected pair with 448 px crop embeddings (CV only)
CONFIGS.update({f"{k}_448": dict(CONFIGS[k], images=["tight13_448", "ctx25_448"])
                for k in ["v2_ctx_set_b", "v2_ctx_set_s_sog"]})
# s43: the same pair with SAM-mask-pooled embeddings, added to (mpadd) or replacing (mprep) the global ones (CV only)
CONFIGS.update({f"{k}_{v}": dict(CONFIGS[k], images=imgs)
                for k in ["v2_ctx_set_b", "v2_ctx_set_s_sog"]
                for v, imgs in (("mpadd", ["tight13", "tight13_maskpool", "ctx25", "ctx25_maskpool"]),
                                ("mprep", ["tight13_maskpool", "ctx25_maskpool"]))})
DEFAULT = dict(backbone="dinov2_s", images=["tight13", "ctx25"], tabular=["gwo", "geom", "shape", "contrast"],
               photo_stats=True, context=True, full_image=False, d=128, layers=2, heads=4, dropout=0.2,
               lr=1e-3, wd=1e-4, epochs=60, patience=8, photos_per_batch=16, loss="la", tau=1.0)


def features(cfg, df):
    bbs = cfg["backbone"] if isinstance(cfg["backbone"], list) else [cfg["backbone"]]
    parts = [np.load(EMB / f"{b}__{i}.npy") for b in bbs for i in cfg["images"]]
    F2 = pd.read_csv(OUT / "features_v2.csv")
    groups = json.load(open(OUT / "features_v2_groups.json"))
    if cfg.get("gwo_sel"):  # s48 per-turn GWO-PSO subset (optional key); its columns may be only in features.csv
        groups["gwo"] = json.load(open(cfg["gwo_sel"]))["selected"]
        missing = [c for c in groups["gwo"] if c not in F2]
        if missing:
            F2 = pd.concat([F2, pd.read_csv(OUT / "features.csv", usecols=missing)], axis=1)
    tab = cfg["tabular"] + (["photoctx"] if cfg["photo_stats"] and cfg["context"] else [])
    parts.append(F2[[c for t in tab for c in groups[t]]].values)
    X = np.hstack(parts).astype(np.float32)
    full = np.load(EMB / "mobilenetv2_fullimage.npy").astype(np.float32) if cfg["full_image"] else None
    return X, full


class SetNet(nn.Module):
    def __init__(self, cfg, d_in, d_full):
        super().__init__()
        d = cfg["d"]
        self.tok = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(d, d))
        self.full = nn.Linear(d_full, d) if d_full else None
        self.enc = (nn.TransformerEncoder(nn.TransformerEncoderLayer(d, cfg["heads"], 2 * d, cfg["dropout"],
                                                                     batch_first=True, norm_first=True),
                                          cfg["layers"]) if cfg["context"] else None)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, NUM_CLASSES))

    def forward(self, x, pad, full=None):
        h = self.tok(x)
        if self.full is not None:
            h = h + self.full(full)[:, None]
        if self.enc is not None:
            h = h + self.enc(h, src_key_padding_mask=pad)
        return self.head(h)


def photo_batches(photo_rows, photos, bs, shuffle, rng=None):
    order = rng.permutation(len(photos)) if shuffle else np.arange(len(photos))
    for s in range(0, len(order), bs):
        yield [photo_rows[photos[i]] for i in order[s:s + bs]]


def run_one(name, cfg, df, mode, fold, seed):
    cfg = {**DEFAULT, **cfg}
    df = apply_split(df, cfg.get("split", "v1"))  # optional key, kept out of DEFAULT: old cfg hashes kept
    run = RunDir("p2ctx" if mode == "cv" else "final", name, cfg, mode, fold, seed,
                 data_files=[OUT / "features_v2.csv"])
    if run.done:
        print(f"  {name} {mode}_{fold} seed {seed}: done, skipped", flush=True)
        return
    T.setup(seed)
    tr, val, ev = T.dev_split(df, mode, fold, seed)
    X, full = features(cfg, df)
    sc = StandardScaler().fit(X[tr])
    Xt = torch.tensor(np.nan_to_num(sc.transform(X)), dtype=torch.float32, device=T.DEV)
    Ft = None
    if full is not None:
        fs = StandardScaler().fit(full[tr])
        Ft = torch.tensor(fs.transform(full), dtype=torch.float32, device=T.DEV)
    y_np = df["class"].values
    y = torch.tensor(y_np, device=T.DEV)
    photo_rows = {p: np.array(ix) for p, ix in df.groupby("image_path").indices.items()}
    split_photos = {k: [p for p, ix in photo_rows.items() if m[ix[0]]] for k, m in (("tr", tr), ("val", val), ("eval", ev))}
    model = SetNet(cfg, X.shape[1], 0 if full is None else full.shape[1]).to(T.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    loss_fn = T.LongTailLoss(cfg["loss"], np.bincount(y_np[tr], minlength=NUM_CLASSES), cfg["epochs"],
                             tau=cfg["tau"]).to(T.DEV)

    def pack(rows_list):
        L = max(len(r) for r in rows_list)
        idx = np.full((len(rows_list), L), -1)
        for i, r in enumerate(rows_list):
            idx[i, :len(r)] = r
        it = torch.tensor(idx, device=T.DEV)
        pad = it < 0
        x = Xt[it.clamp_min(0)]
        f = Ft[it[:, 0]] if Ft is not None else None
        return it, pad, x, f

    def train_epoch(ep):
        model.train()
        rng = np.random.RandomState(seed * 1000 + ep)
        tot, n = 0.0, 0
        for rows_list in photo_batches(photo_rows, split_photos["tr"], cfg["photos_per_batch"], True, rng):
            it, pad, x, f = pack(rows_list)
            out = model(x, pad, f)[~pad]
            yy = y[it[~pad]]
            loss = loss_fn(out, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(yy), n + len(yy)
        return tot / n

    @torch.no_grad()
    def evaluate(m, split):
        m.eval()
        idx_all, probs = [], []
        for rows_list in photo_batches(photo_rows, split_photos[split], 64, False):
            it, pad, x, f = pack(rows_list)
            probs.append(m(x, pad, f)[~pad].float().softmax(1).cpu().numpy())
            idx_all.append(it[~pad].cpu().numpy())
        idx_all, probs = np.concatenate(idx_all), np.concatenate(probs)
        order = np.argsort(idx_all)
        idx_all, probs = idx_all[order], probs[order]
        return T.eval_metrics(y_np[idx_all], probs), probs

    print(f"  {name} {mode}_{fold} seed {seed}: photos tr {len(split_photos['tr'])} val {len(split_photos['val'])} "
          f"eval {len(split_photos['eval'])}", flush=True)
    status, best_ep, best_val = T.fit(run, model, opt, sched, train_epoch, evaluate, cfg["epochs"], cfg["patience"],
                                      loss_fn=loss_fn)
    em, eprobs = evaluate(model, "eval")
    _, vprobs = evaluate(model, "val")
    run.finish(status, best_ep, best_val, em, eval_idx=np.flatnonzero(ev), eval_probs=eprobs,
               val_idx=np.flatnonzero(val), val_probs=vprobs)
    print(f"  -> {status} best_epoch {best_ep} val mF1 {best_val:.4f} | eval acc {em['accuracy']:.4f} "
          f"mF1 {em['macro_f1']:.4f}", flush=True)
    return em


def main():
    name, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "cv")
    rest = [int(a) for a in sys.argv[3:]]
    df = pd.read_csv(OUT / "features.csv")
    cfg = CONFIGS[name]
    if mode == "cv":
        for fold in rest or [1, 2, 3, 4]:
            run_one(name, cfg, df, "cv", fold, 42)
    elif mode == "cvseeds":  # every CV fold x all 5 seeds, for seed-ensemble screening (s15_ensemble.py)
        for fold in [1, 2, 3, 4]:
            for seed in SEEDS:
                run_one(name, cfg, df, "cv", fold, seed)
    else:
        for seed in rest or SEEDS:
            run_one(name, cfg, df, "final", 0, seed)


if __name__ == "__main__":
    main()
