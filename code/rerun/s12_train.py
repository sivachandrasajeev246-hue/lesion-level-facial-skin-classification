"""Step 12: general fine-tuning trainer for ROI crops (+ extra channels, + tabular features), with structured
checkpoints (ckpt.py), early stopping, EMA, bf16 AMP, LP-FT, long-tail losses and gated fusion.

Configs live in s12_configs.py; run:  python s12_train.py <config name> [cv|final] [folds/seeds...]
  cv:    grouped CV on training folds 1-4 (default folds 1 2 3 4, seed 42)  -> screening
  final: train on folds 1-4, evaluate once on fold 0 (seeds 42 52 62 72 82)
"""
import json
import sys

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

import trainutil as T
from ckpt import RunDir
from common import NUM_CLASSES, OUT, ROOT, SEEDS, apply_split

CACHE = OUT / "cache"
SOURCES = ROOT / "external" / "sources"  # extra training datasets built by s25 (one classifier head each)
ARRAYS = {"tight13": OUT / "crops224_ctx.npy", "tight": OUT / "crops224.npy"}  # s10 adds more under outputs/cache
BACKBONES = {"mobilenetv2": "mobilenetv2_100.ra_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k",
             "convnext_tiny": "convnext_tiny.fb_in1k", "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
             "dinov2_b": "vit_base_patch14_dinov2.lvd142m", "vit_base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
             "swin_t": "swin_tiny_patch4_window7_224.ms_in1k"}  # timm swin: pooled (B, 768) with num_classes=0

DEFAULT = dict(backbone="mobilenetv2", rgb="tight13", rgb2=None, extra=[], res=224, hc="gwo", hc_file="features.csv",
               fusion="concat", hc_dropout=0.0, freeze_frac=0.55, lr=1e-4, head_lr=1e-4, wd=1e-4, llrd=1.0,
               epochs=15, patience=5, batch=32, warmup=0, ema=0.0, loss="ce", tau=1.0, smoothing=0.0,
               group_weight=False, lpft=False, aug="flip", tta=True, grad_ckpt=False, limit=None)


def array(name):
    p = ARRAYS.get(name, CACHE / f"{name}.npy")
    return np.load(p, mmap_mode="r")


class Concat:
    """Rows of several memmapped arrays as one array for T.Batches (indexed with sorted index arrays).
    parts: [(array, rows)] where rows selects (sorted) rows of that array, or None for all of them."""

    def __init__(self, parts):
        self.parts = parts
        self.offs = np.cumsum([0] + [len(a) if r is None else len(r) for a, r in parts])
        self.shape = (int(self.offs[-1]), *parts[0][0].shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, b):
        k = np.searchsorted(self.offs, b, side="right") - 1
        out = []
        for j in np.unique(k):
            a, rows = self.parts[j]
            i = b[k == j] - self.offs[j]
            out.append(a[i if rows is None else rows[i]])
        return np.concatenate(out)


def add_sources(cfg, df, masks, seed):
    """Append the `train` ROIs of each extra source after our rows. They only ever train their own head (never
    val / eval), keep their own labels, and are grouped by duplicate cluster for the group weights.
    -> combined df, extended (tr, val, ev), source id per row (0 = ours), per-source dicts."""
    parts, extra = [df], []
    for k, name in enumerate(cfg["sources"], 1):
        d = SOURCES / name
        r = pd.read_csv(d / "rois.csv")
        rows = np.flatnonzero((r.role == "train").values & (r["class"].values >= 0))
        if cfg["limit"]:  # smoke tests only
            rows = np.sort(np.random.RandomState(seed).permutation(rows)[:cfg["limit"]])
        classes = json.load(open(d / "classes.json"))["classes"]
        y = r["class"].values[rows]
        parts.append(pd.DataFrame({"class": y, "group": [f"{name}:{c}" for c in r.cluster.values[rows]], "fold": -1}))
        extra.append({"name": name, "dir": d, "rows": rows, "counts": np.bincount(y, minlength=len(classes)),
                      "feats": pd.read_csv(d / "features_v2.csv").iloc[rows]})
        print(f"  + source {name}: {len(rows)} train ROIs, {len(classes)} classes", flush=True)
    n = sum(len(p) for p in parts[1:])
    out = pd.concat(parts, ignore_index=True)
    tr, val, ev = (np.concatenate([m, np.full(n, fill)]) for m, fill in zip(masks, (True, False, False)))
    src = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    return out, (tr, val, ev), src, extra


def hc_matrix(cfg, df, tr, extra_feats=()):
    if cfg["hc"] in (None, "none"):
        return None, []
    feats = pd.concat([pd.read_csv(OUT / cfg["hc_file"])] + list(extra_feats), ignore_index=True)
    gwo = json.load(open(cfg.get("gwo_sel") or OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    if cfg["hc"] == "gwo":
        cols = gwo
    elif isinstance(cfg["hc"], list):
        cols = cfg["hc"]
    else:  # a prefix group defined in s10, e.g. "geom", "geom+gwo"
        groups = json.load(open(OUT / "features_v2_groups.json"))
        groups["gwo"] = gwo
        cols = [c for g in cfg["hc"].split("+") for c in groups[g]]
    missing = [c for c in cols if c not in feats]
    if missing:  # s48 per-turn GWO-PSO subsets (optional cfg key gwo_sel) may pick columns only in features.csv
        assert cfg.get("gwo_sel") and not extra_feats, missing
        feats = pd.concat([feats, pd.read_csv(OUT / "features.csv", usecols=missing)], axis=1)
    X = feats[cols].values.astype(np.float32)
    sc = StandardScaler().fit(X[tr])
    return np.nan_to_num(sc.transform(X)).astype(np.float32), cols


def make_head(d, n_hc, n_out):
    return (nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, n_out))
            if n_hc == 0 else
            nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU(),
                          nn.Linear(128, n_out)))


class Net(nn.Module):
    def __init__(self, cfg, n_hc, extra_heads=()):
        super().__init__()
        in_ch = 3 + sum(array(e).shape[-1] for e in cfg["extra"])
        kw = {"img_size": cfg["res"]} if any(k in cfg["backbone"] for k in ("dinov2", "vit", "swin")) else {}
        self.backbone = timm.create_model(BACKBONES[cfg["backbone"]], pretrained=True, num_classes=0,
                                          in_chans=in_ch, **kw)  # timm adapts the stem for in_chans != 3
        if cfg["grad_ckpt"]:
            self.backbone.set_grad_checkpointing(True)
        params = list(self.backbone.parameters())
        n_freeze = int(cfg["freeze_frac"] * sum(p.numel() for p in params))
        seen = 0
        for p in params:  # timm parameters are ordered input -> output
            if seen < n_freeze:
                p.requires_grad = False
            seen += p.numel()
        self.frozen_norms = [m for m in self.backbone.modules()
                             if isinstance(m, nn.modules.batchnorm._BatchNorm)
                             and not any(p.requires_grad for p in m.parameters())]
        self.dual = cfg["rgb2"] is not None  # second (wider) crop through the shared backbone
        if self.dual and in_ch != 3:
            raise ValueError("dual crop is RGB-only")
        d = self.backbone.num_features * (2 if self.dual else 1)
        self.fusion, self.hc_dropout, self.n_hc = cfg["fusion"], cfg["hc_dropout"], n_hc
        if n_hc and self.fusion in ("proj", "gated"):
            self.proj = nn.Sequential(nn.Linear(n_hc, 32), nn.BatchNorm1d(32), nn.ReLU())
            if self.fusion == "gated":
                self.gate = nn.Sequential(nn.Linear(d + n_hc, 32), nn.Sigmoid())
            d += 32
        else:
            d += n_hc
        self.head = make_head(d, n_hc, NUM_CLASSES)  # our 6 classes; forward() always uses this head
        self.extra_heads = nn.ModuleList([make_head(d, n_hc, n) for n in extra_heads])  # one per extra source

    def train(self, mode=True):
        super().train(mode)
        for m in self.frozen_norms:
            m.eval()
        return self

    def fuse(self, z, h):
        if h is None:
            return z
        if self.training and self.hc_dropout > 0:
            h = h * (torch.rand(len(h), 1, device=h.device) >= self.hc_dropout)
        if self.fusion == "concat":
            return torch.cat([z, h], 1)
        p = self.proj(h)
        if self.fusion == "gated":
            p = p * self.gate(torch.cat([z, h], 1))
        return torch.cat([z, p], 1)

    def features(self, x, x2=None):
        if x2 is None:
            return self.backbone(x)
        z = self.backbone(torch.cat([x, x2]))
        return torch.cat(z.chunk(2), 1)

    def forward(self, x, h=None, x2=None):
        return self.head(self.fuse(self.features(x, x2), h))


def param_groups(model, cfg):
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    bb = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": head, "lr": cfg["head_lr"]}]
    if cfg["llrd"] == 1.0:
        groups.append({"params": [p for _, p in bb], "lr": cfg["lr"]})
    else:  # layer-wise decay over 8 depth buckets of the trainable backbone parameters
        for k, chunk in enumerate(np.array_split(np.arange(len(bb)), 8)):
            groups.append({"params": [bb[i][1] for i in chunk], "lr": cfg["lr"] * cfg["llrd"] ** (7 - k)})
    return [g for g in groups if g["params"]]


def run_one(name, cfg, df, mode, fold, seed, phase):
    cfg = {**DEFAULT, **cfg}
    df = apply_split(df, cfg.get("split", "v1"))  # optional keys (split, caug) stay out of DEFAULT: old cfg hashes kept
    src_names = cfg.get("sources") or []  # optional key, kept out of DEFAULT
    run = RunDir(phase, name, cfg, mode, fold, seed,
                 data_files=[OUT / cfg["hc_file"]] + [SOURCES / s / "rois.csv" for s in src_names])
    if run.done:
        print(f"  {name} {mode}_{fold} seed {seed}: done, skipped", flush=True)
        return
    T.setup(seed)
    tr, val, ev = T.dev_split(df, mode, fold, seed)
    if cfg.get("exclude_fold"):  # s44 inner models (optional key): one more CV fold left out of train / val
        out = df["fold"].values == cfg["exclude_fold"]
        assert not (out & ev).any()
        tr, val = tr & ~out, val & ~out
    if cfg["limit"]:  # smoke tests only
        rng = np.random.RandomState(seed)
        for m in (tr, val, ev):
            keep = rng.permutation(np.flatnonzero(m))[:cfg["limit"]]
            m[:] = False
            m[keep] = True
    # s28 fix tests (optional keys): remove suspect rows from training only; the eval fold is never touched
    drop = np.zeros(len(df), bool)
    if cfg.get("drop_groups"):  # regex on the source photo name, e.g. the phone session
        drop |= df.group.str.contains(cfg["drop_groups"]).values
    if cfg.get("drop_rows"):  # csv with a `row` column (e.g. cleanlab flags); an `eval_fold` column = per-fold flags
        fl = pd.read_csv(OUT / cfg["drop_rows"])
        if "eval_fold" in fl:
            assert mode == "cv", "per-fold drop_rows only for CV runs"
            fl = fl[fl.eval_fold == fold]
        drop[fl["row"].values] = True
    if drop.any():  # only tr / val change; listed eval rows stay in ev
        tr, val = tr & ~drop, val & ~drop
        print(f"  dropped from train/val: {int(drop.sum() - (drop & ev).sum())} rows", flush=True)
    if cfg.get("train_frac"):  # learning curve (optional key): seeded fraction of the training photos; val / eval kept
        g = np.unique(df.group.values[tr])
        keep = np.random.RandomState(seed).permutation(g)[:max(1, int(round(cfg["train_frac"] * len(g))))]
        n0, tr = tr.sum(), tr & df.group.isin(keep).values
        print(f"  train_frac {cfg['train_frac']}: kept {len(keep)}/{len(g)} photos, {tr.sum()}/{n0} rows", flush=True)
    assert not (cfg.get("coarse_head") and cfg["lpft"]), "coarse head: lpft not supported"
    src, extra = np.zeros(len(df), int), []
    if src_names:
        assert not cfg["lpft"] and not cfg["extra"], "multi-source: lpft / extra channels not supported"
        df, (tr, val, ev), src, extra = add_sources(cfg, df, (tr, val, ev), seed)
    y_np = df["class"].values
    H_np, _ = hc_matrix(cfg, df, tr, [e["feats"] for e in extra])
    H = None if H_np is None else torch.tensor(H_np, device=T.DEV)
    y = torch.tensor(y_np, device=T.DEV)
    sw = torch.ones(len(df), device=T.DEV)
    if cfg["group_weight"]:
        sw[torch.tensor(np.flatnonzero(tr), device=T.DEV)] = torch.tensor(T.group_weights(df, tr),
                                                                         dtype=torch.float32, device=T.DEV)
    for pattern, scale in (cfg.get("group_scale") or {}).items():  # down-weight photos by name, e.g. {regex: 0.3}
        sw[torch.tensor(np.flatnonzero(df.group.astype(str).str.contains(pattern).values), device=T.DEV)] *= scale
    views = [cfg["rgb"]] + list(cfg["extra"]) + ([cfg["rgb2"]] if cfg["rgb2"] else [])
    arrays = [array(v) for v in views]
    if extra:  # source crops follow our rows, in the order add_sources appended them
        arrays = [Concat([(a, None)] + [(np.load(e["dir"] / f"crops_{v}.npy", mmap_mode="r"), e["rows"])
                                        for e in extra]) for a, v in zip(arrays, views)]
    n_img = 1 + len(cfg["extra"])
    coarse = cfg.get("coarse_head")  # optional: our class -> coarse group id; auxiliary head on our rows (last head)
    model = Net(cfg, 0 if H is None else H.shape[1],
                [len(e["counts"]) for e in extra] + ([max(coarse) + 1] if coarse else [])).to(T.DEV)
    dc = timm.data.resolve_data_config({}, model=model.backbone)
    mean = torch.tensor(dc["mean"], device=T.DEV).view(1, 3, 1, 1)
    std = torch.tensor(dc["std"], device=T.DEV).view(1, 3, 1, 1)

    def one(ts, aug, flip, cp=None):
        x = T.to_float(ts[0])
        if cp is not None:  # colour jitter on the RGB crop before normalisation
            x = T.colour_jitter(x, cp)
        x = (x - mean) / std
        if len(ts) > 1:
            x = torch.cat([x] + [(T.to_float(t) - 0.5) / 0.5 for t in ts[1:]], 1)
        if x.shape[-1] != cfg["res"]:
            x = nn.functional.interpolate(x, size=cfg["res"], mode="bilinear", align_corners=False)
        if aug == "flip":
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
        elif aug == "affine":
            x = T.gpu_augment(x)
        return x.flip(3) if flip else x

    def inputs(ts, aug, flip=False):
        """-> (main crop with extra channels, optional second crop)."""
        cp = T.colour_params(len(ts[0]), T.DEV) if aug and cfg.get("caug") else None  # same for both crops
        x2 = one(ts[n_img:], aug, flip, cp) if cfg["rgb2"] else None
        return one(ts[:n_img], aug, flip, cp), x2

    def forward(m, b, ts, flip):
        bt = torch.as_tensor(b, device=T.DEV)
        x, x2 = inputs(ts, None, flip)
        return m(x, None if H is None else H[bt], x2)

    counts = np.bincount(y_np[tr & (src == 0)], minlength=NUM_CLASSES)
    loss_fn = T.LongTailLoss(cfg["loss"], counts, cfg["epochs"], tau=cfg["tau"],
                             smoothing=cfg["smoothing"]).to(T.DEV)
    src_loss = [T.LongTailLoss(cfg["loss"], e["counts"], cfg["epochs"], tau=cfg["tau"],
                               smoothing=cfg["smoothing"]).to(T.DEV) for e in extra]
    src_t = torch.tensor(src, device=T.DEV)
    tr_idx = np.flatnonzero(tr)
    if coarse:
        cmap = np.array(coarse)
        yc = torch.tensor(cmap[np.where(src == 0, y_np, 0)], device=T.DEV)
        coarse_loss = T.LongTailLoss(cfg["loss"], np.bincount(cmap[y_np[tr & (src == 0)]], minlength=cmap.max() + 1),
                                     cfg["epochs"], tau=cfg["tau"]).to(T.DEV)

    def batch_loss(x, x2, bt):
        """Our rows go through our head, each source's rows through its own head; mean over the whole batch.
        Optional: extra sources scaled by `source_weight`; auxiliary coarse-group loss on our rows (`coarse_w`)."""
        hb = None if H is None else H[bt]
        if not extra and not coarse:
            with torch.autocast("cuda", dtype=T.AMP_DTYPE):
                out = model(x, hb, x2)
            return loss_fn(out, y[bt], sw[bt])
        with torch.autocast("cuda", dtype=T.AMP_DTYPE):
            z = model.fuse(model.features(x, x2), hb)
        sb, loss = src_t[bt], 0.0
        for k in sb.unique().tolist():
            m = sb == k
            head, lf = (model.head, loss_fn) if k == 0 else (model.extra_heads[k - 1], src_loss[k - 1])
            with torch.autocast("cuda", dtype=T.AMP_DTYPE):
                logits = head(z[m])
            w = 1.0 if k == 0 else cfg.get("source_weight", 1.0)
            loss = loss + w * lf(logits, y[bt][m], sw[bt][m]) * (m.sum() / len(bt))
            if k == 0 and coarse:
                with torch.autocast("cuda", dtype=T.AMP_DTYPE):
                    lc = model.extra_heads[-1](z[m])
                loss = loss + cfg.get("coarse_w", 0.5) * coarse_loss(lc, yc[bt][m], sw[bt][m]) * (m.sum() / len(bt))
        return loss

    if cfg["lpft"]:  # stage 1: head only on cached frozen features (seconds), then full FT
        with torch.no_grad():
            model.eval()
            feats = []
            for b, ts in T.Batches(arrays, tr_idx, 128, False):
                with torch.autocast("cuda", dtype=T.AMP_DTYPE):
                    feats.append(model.features(*inputs(ts, None)).float())
            Z = torch.cat(feats)
        hopt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("backbone.")],
                                 lr=1e-3, weight_decay=1e-4)
        model.train()
        g = torch.Generator().manual_seed(seed)
        ti = torch.tensor(tr_idx, device=T.DEV)
        for _ in range(10):
            for bb in torch.randperm(len(ti), generator=g).split(64):
                bb = bb.to(T.DEV)
                z = Z[bb]
                out = model.head(model.fuse(z, None if H is None else H[ti[bb]]))
                loss = loss_fn(out, y[ti[bb]])
                hopt.zero_grad(set_to_none=True)
                loss.backward()
                hopt.step()
        del Z

    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["wd"], fused=True)
    warm, E = cfg["warmup"], cfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / (warm + 1) if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, E - warm))))
    ema = T.EMA(model, cfg["ema"]) if cfg["ema"] else None

    def train_epoch(ep):
        model.train()
        tot, n = 0.0, 0
        for b, ts in T.Batches(arrays, tr_idx, cfg["batch"], True, seed, ep, drop_last=True):
            bt = torch.as_tensor(b, device=T.DEV)
            x, x2 = inputs(ts, cfg["aug"])
            loss = batch_loss(x, x2, bt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(model)
            tot, n = tot + loss.item() * len(b), n + len(b)
        return tot / n

    def evaluate(m, split):
        mask = {"val": val, "eval": ev}[split]
        idx = np.flatnonzero(mask)
        probs = T.predict(m, T.Batches(arrays, idx, 128, False), forward, tta=cfg["tta"] and split == "eval")
        return T.eval_metrics(y_np[idx], probs), probs

    print(f"  {name} {mode}_{fold} seed {seed}: train {tr.sum()} val {val.sum()} eval {ev.sum()}", flush=True)
    status, best_ep, best_val = T.fit(run, model, opt, sched, train_epoch, evaluate, E, cfg["patience"],
                                      ema=ema, loss_fn=loss_fn)
    final_model = ema.module if ema is not None else model
    em, eprobs = evaluate(final_model, "eval")
    _, vprobs = evaluate(final_model, "val")
    run.finish(status, best_ep, best_val, em, eval_idx=np.flatnonzero(ev), eval_probs=eprobs,
               val_idx=np.flatnonzero(val), val_probs=vprobs)
    print(f"  -> {status} best_epoch {best_ep} val mF1 {best_val:.4f} | eval acc {em['accuracy']:.4f} "
          f"mF1 {em['macro_f1']:.4f}", flush=True)
    del model, ema, opt
    torch.cuda.empty_cache()
    return em


def main():
    from s12_configs import CONFIGS, PHASE
    name, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "cv")
    rest = [int(a) for a in sys.argv[3:]]
    df = pd.read_csv(OUT / "features.csv")
    cfg = CONFIGS[name]
    if mode == "cv":
        for fold in rest or [1, 2, 3, 4]:
            run_one(name, cfg, df, "cv", fold, 42, PHASE.get(name, "p2"))
    else:
        for seed in rest or SEEDS:
            run_one(name, cfg, df, "final", 0, seed, "final")


if __name__ == "__main__":
    main()
