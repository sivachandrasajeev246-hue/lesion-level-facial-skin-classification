"""Step 42: end-to-end context model. The improved MobileNetV2 (dual crop + handcrafted features) is fine-tuned
together with a set transformer over all lesions of a photo. CV only (folds 1-4); the test fold is never scored.

Per training step: a few photos (<= 32 lesions in total) -> every lesion's 1.3x and 2.5x crops through the shared,
trainable MobileNetV2 -> [features + projected handcrafted features] -> token MLP -> 2-layer set transformer per
photo (lesions see the other lesions' images, never their labels) -> 6 class logits per lesion. The logit-adjusted,
group-weighted loss back-propagates through the transformer into the backbone. No colour jitter (user decision,
2026-11-04): random horizontal flips only. Photos with more than 32 lesions train on a random 32-lesion subset per
step; evaluation always uses every lesion of the photo.

  python s42_ctx_finetune.py cv [seeds...]   pre-register, then folds 1-4 (default seed 42)
  python s42_ctx_finetune.py compare         -> results/screen_ctx_finetune.csv, ctx_finetune_decision.json
  python s42_ctx_finetune.py smoke           2 epochs on a small subset (no checkpoint reuse)
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import trainutil as T
from ckpt import CKPT, RunDir
from common import NUM_CLASSES, OUT, SEEDS, apply_split
from s04_models import RES, cluster_bootstrap
from s12_train import DEFAULT as S12_DEFAULT, Net, array, hc_matrix
from s15_ensemble import member_probs, score

NAME = "v2_ctxft_mnv2"
CFG = dict(S12_DEFAULT, backbone="mobilenetv2", rgb="tight13", rgb2="ctx25", hc="gwo+geom+shape+contrast+photoctx",
           hc_file="features_v2.csv", fusion="proj", freeze_frac=0.24, loss="la", group_weight=True, aug="flip",
           tta=True, split="v2", lr=1e-4, set_lr=5e-4, wd=1e-4, epochs=15, patience=5, max_lesions=32,
           d=128, layers=2, heads=4, dropout=0.2)
BASELINES = {"main recipe, colour aug (c2_caug)": "c2_caug", "main recipe, no colour aug (c0_v2_base)": "c0_v2_base"}
PREREG_FILE = RES / "prereg_ctx_finetune.json"
PREREG = {
    "written": "2026-11-04, before any run of the end-to-end context model",
    "model": "improved MobileNetV2 encoder (dual crop, gwo+geom+shape+contrast+photoctx features, proj fusion, "
             "freeze 24%) + 2-layer set transformer (d 128, 4 heads), trained end-to-end; flips only, no colour "
             "jitter; LA loss + group weights; backbone lr 1e-4, other modules 5e-4; 15 epochs, patience 5; flip TTA",
    "data": "split v2 CV folds 1-4; fold_v2 0 (test) is never scored in this step",
    "step 1": "seed 42, pooled out-of-fold macro-F1 vs the same-seed MobileNetV2 recipe without colour aug "
              "(c0_v2_base) and with it (c2_caug); photo-bootstrap 95% CI of the difference",
    "rule": "promising only if the gain vs c0_v2_base is >= +0.01 AND its CI lower bound is > 0; then run 4 more "
            "seeds on CV; otherwise stop",
    "after": "no test-fold evaluation in this step; the user decides afterwards",
}


class CtxFT(nn.Module):
    def __init__(self, cfg, n_hc):
        super().__init__()
        self.enc = Net(cfg, n_hc)  # backbone + handcrafted projection of the main model; its head is unused
        d_in = self.enc.backbone.num_features * 2 + (32 if n_hc else 0)
        d = cfg["d"]
        self.tok = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(d, d))
        self.ctx = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, cfg["heads"], 2 * d, cfg["dropout"],
                                                                    batch_first=True, norm_first=True), cfg["layers"])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, NUM_CLASSES))
        del self.enc.head, self.enc.extra_heads

    def train(self, mode=True):
        super().train(mode)
        self.enc.train(mode)  # keeps the frozen BatchNorms in eval mode
        return self

    def forward(self, x, x2, h, sets):
        """x, x2: crops of all lesions in the batch; sets: list of index arrays (one per photo) into them."""
        z = self.tok(self.enc.fuse(self.enc.features(x, x2), h))
        L = max(len(s) for s in sets)
        pad = torch.ones(len(sets), L, dtype=torch.bool, device=z.device)
        tokens = z.new_zeros(len(sets), L, z.shape[1])
        for i, s in enumerate(sets):
            tokens[i, :len(s)], pad[i, :len(s)] = z[s], False
        out = tokens + self.ctx(tokens, src_key_padding_mask=pad)
        return self.head(torch.cat([out[i, :len(s)] for i, s in enumerate(sets)]))


def run_one(cfg, df, fold, seed, name=NAME, phase="p2ctx"):
    df = apply_split(df, cfg["split"])
    run = RunDir(phase, name, cfg, "cv", fold, seed, data_files=[OUT / cfg["hc_file"]])
    if run.done:
        print(f"  {name} cv_{fold} seed {seed}: done, skipped", flush=True)
        return
    T.setup(seed)
    tr, val, ev = T.dev_split(df, "cv", fold, seed)
    if cfg.get("limit"):  # smoke test only: a few photos per split
        rng = np.random.RandomState(seed)
        for m in (tr, val, ev):
            keep = set(rng.permutation(df.image_path[m].unique())[:cfg["limit"]])
            m &= df.image_path.isin(keep).values
    y_np = df["class"].values
    H_np, _ = hc_matrix(cfg, df, tr)
    H = torch.tensor(H_np, device=T.DEV)
    y = torch.tensor(y_np, device=T.DEV)
    sw = torch.ones(len(df), device=T.DEV)
    sw[torch.tensor(np.flatnonzero(tr), device=T.DEV)] = torch.tensor(T.group_weights(df, tr), dtype=torch.float32,
                                                                     device=T.DEV)
    A1, A2 = array(cfg["rgb"]), array(cfg["rgb2"])
    photo_rows = {p: np.array(ix) for p, ix in df.groupby("image_path").indices.items()}
    photos = {k: [p for p, ix in photo_rows.items() if m[ix[0]]] for k, m in (("tr", tr), ("val", val), ("eval", ev))}
    model = CtxFT(cfg, H.shape[1]).to(T.DEV)
    import timm
    dc = timm.data.resolve_data_config({}, model=model.enc.backbone)
    mean = torch.tensor(dc["mean"], device=T.DEV).view(1, 3, 1, 1)
    std = torch.tensor(dc["std"], device=T.DEV).view(1, 3, 1, 1)

    def crops(rows, aug, flip=False):
        o = np.argsort(rows)  # memmap reads in sorted order, then back to the requested order
        back = np.argsort(o)
        out = []
        for A in (A1, A2):
            x = T.to_float(torch.from_numpy(np.ascontiguousarray(A[rows[o]])).to(T.DEV))[back]
            x = (x - mean) / std
            if aug:
                x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
            out.append(x.flip(3) if flip else x)
        return out

    def step_batches(rng):
        """Photo groups with <= max_lesions lesions per step; larger photos -> one random subset each."""
        order = rng.permutation(len(photos["tr"]))
        cur, n = [], 0
        for i in order:
            r = photo_rows[photos["tr"][i]]
            if len(r) > cfg["max_lesions"]:
                r = np.sort(rng.choice(r, cfg["max_lesions"], replace=False))
            if n + len(r) > cfg["max_lesions"] and cur:
                yield cur
                cur, n = [], 0
            cur.append(r)
            n += len(r)
        if cur:
            yield cur

    def run_sets(m, sets, aug, flip=False):
        rows = np.concatenate(sets)
        offs = np.cumsum([0] + [len(s) for s in sets])
        idx = [torch.arange(offs[i], offs[i + 1], device=T.DEV) for i in range(len(sets))]
        x, x2 = crops(rows, aug, flip)
        with torch.autocast("cuda", dtype=T.AMP_DTYPE):
            return rows, m(x, x2, H[torch.as_tensor(rows, device=T.DEV)], idx)

    counts = np.bincount(y_np[tr], minlength=NUM_CLASSES)
    loss_fn = T.LongTailLoss(cfg["loss"], counts, cfg["epochs"], tau=cfg["tau"]).to(T.DEV)
    bb = [p for n, p in model.named_parameters() if n.startswith("enc.backbone.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("enc.backbone.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr"]}, {"params": rest, "lr": cfg["set_lr"]}],
                            weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])

    def train_epoch(ep):
        model.train()
        rng = np.random.RandomState(seed * 1000 + ep)
        tot, n = 0.0, 0
        for sets in step_batches(rng):
            if sum(len(s) for s in sets) < 2:  # BatchNorm in the feature projection needs >= 2 lesions
                continue
            rows, out = run_sets(model, sets, True)
            bt = torch.as_tensor(rows, device=T.DEV)
            loss = loss_fn(out, y[bt], sw[bt])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(rows), n + len(rows)
        return tot / n

    @torch.no_grad()
    def evaluate(m, split):
        m.eval()
        rows_all, probs = [], []
        plist = photos[split]
        for s in range(0, len(plist), 8):
            sets = [photo_rows[p] for p in plist[s:s + 8]]
            rows, out = run_sets(m, sets, False)
            p = out.float().softmax(1)
            if cfg["tta"] and split == "eval":
                p = (p + run_sets(m, sets, False, True)[1].float().softmax(1)) / 2
            rows_all.append(rows)
            probs.append(p.cpu().numpy())
        rows_all, probs = np.concatenate(rows_all), np.concatenate(probs)
        o = np.argsort(rows_all)
        return T.eval_metrics(y_np[rows_all[o]], probs[o]), probs[o]

    print(f"  {name} cv_{fold} seed {seed}: photos tr {len(photos['tr'])} val {len(photos['val'])} "
          f"eval {len(photos['eval'])}", flush=True)
    status, best_ep, best_val = T.fit(run, model, opt, sched, train_epoch, evaluate, cfg["epochs"], cfg["patience"],
                                      loss_fn=loss_fn)
    em, eprobs = evaluate(model, "eval")
    _, vprobs = evaluate(model, "val")
    run.finish(status, best_ep, best_val, em, eval_idx=np.flatnonzero(ev), eval_probs=eprobs,
               val_idx=np.flatnonzero(val), val_probs=vprobs)
    print(f"  -> {status} best_epoch {best_ep} val mF1 {best_val:.4f} | eval acc {em['accuracy']:.4f} "
          f"mF1 {em['macro_f1']:.4f}", flush=True)
    del model, opt
    torch.cuda.empty_cache()


def check_prereg():
    assert json.load(open(PREREG_FILE)) == PREREG, "pre-registration changed after it was written"


def cv(seeds):
    if not PREREG_FILE.exists():
        json.dump(PREREG, open(PREREG_FILE, "w"), indent=2)
    check_prereg()
    df = pd.read_csv(OUT / "features.csv")
    for seed in seeds:
        for fold in (1, 2, 3, 4):
            run_one(CFG, df, fold, seed)


def smoke():
    df = pd.read_csv(OUT / "features.csv")
    run_one(dict(CFG, epochs=2, limit=40), df, 1, 42, name="smoke_ctxft", phase="smoke")


def compare():
    check_prereg()
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    y, groups = df["class"].values, df.group.values
    test_rows = set(np.flatnonzero(df.fold.values == 0))

    def folder(phase, name):
        hits = sorted((CKPT / phase).glob(f"{name}__*"))
        assert len(hits) == 1, hits
        return f"{phase}/{hits[0].name}"

    paths = {"end-to-end context MobileNetV2": folder("p2ctx", NAME),
             **{k: folder("p2", v) for k, v in BASELINES.items()},
             "frozen context pair (s40, 5 seeds)": None}

    def oof(path, seed_glob="seed_42"):
        idx, probs = [], []
        for k in (1, 2, 3, 4):
            zs = [np.load(f) for f in sorted((CKPT / path / f"cv_{k}").glob(f"{seed_glob}/preds_eval.npz"))]
            assert zs and not test_rows & set(zs[0]["eval_idx"]) and not test_rows & set(zs[0]["val_idx"])
            idx.append(zs[0]["eval_idx"])
            probs.append(np.mean([z["eval_probs"] for z in zs], 0))
        idx = np.concatenate(idx)
        o = np.argsort(idx)
        return idx[o], np.concatenate(probs).argmax(1)[o]

    rows = []
    for label, p in paths.items():
        if p is None:
            from s40_ctx_v2_reselect import folder as f40
            r = score([f40("v2_ctx_set_b"), f40("v2_ctx_set_s_sog")], y)
        else:
            r = score([p], y)
        rows.append({"model": label, **r})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "screen_ctx_finetune.csv", index=False)
    i_new, p_new = oof(paths["end-to-end context MobileNetV2"])
    out = {}
    for label in BASELINES:
        i_b, p_b = oof(paths[label])
        assert np.array_equal(i_new, i_b)
        out[f"end-to-end vs {label}"] = cluster_bootstrap(y[i_new], p_b[None], p_new[None], groups[i_new])
    ref = out["end-to-end vs main recipe, no colour aug (c0_v2_base)"]
    out["promising"] = bool(ref["delta_macro_f1"] >= 0.01 and ref["ci95_low"] > 0)
    json.dump(out, open(RES / "ctx_finetune_decision.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res[["model", "seeds", "oof_acc", "oof_mF1", "oof_mF1_biastuned"]
                  + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cv":
        cv([int(a) for a in sys.argv[2:]] or [42])
    elif cmd == "smoke":
        smoke()
    else:
        compare()
