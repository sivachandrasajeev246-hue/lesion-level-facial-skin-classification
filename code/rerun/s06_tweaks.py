"""Step 6: small, pre-declared modifications to the paper's MobileNetV2 + GWO-PSO fusion model.

Tweaks (added cumulatively; the final model uses all five, fixed before seeing any test result):
  T1 unfreeze the last MobileNetV2 stages (blocks 5-6 + conv_head), lr 1e-4
  T2 class-weighted cross-entropy (balanced weights from the training split)
  T3 handcrafted projection branch: Linear(7, 32) + BatchNorm + ReLU before concatenation
  T4 context margin: crop 1.3x the bounding box (clipped to the image)
  T5 flip test-time augmentation (average softmax of original and mirrored crop)

Usage: python s06_tweaks.py
"""
import json

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from common import OUT, SEEDS, load_features, set_seed, train_test_masks, NUM_CLASSES
from s02_embed import BACKBONES
from s04_models import RES, cluster_bootstrap, mcnemar_test, metrics
from s05_finetune import load_crops, to_tensor

EPOCHS, BATCH, LR, MARGIN = 15, 32, 1e-4, 1.3
DEV = "cuda"
ABL_SEEDS = SEEDS[:3]

# name: (use handcrafted, unfreeze, weighted loss, projection, context crop, seeds)
VARIANTS = {
    "T1 partial unfreeze": (True, True, False, False, False, ABL_SEEDS),
    "T1+T2 + class-weighted loss": (True, True, True, False, False, ABL_SEEDS),
    "T1-T3 + handcrafted projection": (True, True, True, True, False, ABL_SEEDS),
    "T1-T4 + context margin": (True, True, True, True, True, SEEDS),
    "CNN only + T1,T2,T4": (False, True, True, False, True, SEEDS),
}


def load_context_crops(df):
    cache = OUT / "crops224_ctx.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    arr = np.zeros((len(df), 224, 224, 3), np.uint8)
    last, img = None, None
    for i, r in enumerate(df.itertuples()):
        if r.image_path != last:
            img, last = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB), r.image_path
        h, w = img.shape[:2]
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        hw, hh = (r.x2 - r.x1 + 1) * MARGIN / 2, (r.y2 - r.y1 + 1) * MARGIN / 2
        x1, x2 = max(0, int(round(cx - hw))), min(w, int(round(cx + hw)))
        y1, y2 = max(0, int(round(cy - hh))), min(h, int(round(cy + hh)))
        arr[i] = cv2.resize(img[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)
    np.save(cache, arr)
    return np.load(cache, mmap_mode="r")


class Net(nn.Module):
    def __init__(self, n_hc, unfreeze, project):
        super().__init__()
        self.backbone = timm.create_model(BACKBONES["mobilenetv2"], pretrained=True, num_classes=0)
        self.frozen = []
        if unfreeze:
            trainable = [self.backbone.blocks[5], self.backbone.blocks[6], self.backbone.conv_head, self.backbone.bn2]
            for p in self.backbone.parameters():
                p.requires_grad = False
            for m in trainable:
                for p in m.parameters():
                    p.requires_grad = True
            self.frozen = [self.backbone.conv_stem, self.backbone.bn1, *self.backbone.blocks[:5]]
        self.proj = nn.Sequential(nn.Linear(n_hc, 32), nn.BatchNorm1d(32), nn.ReLU()) if project and n_hc else None
        d = self.backbone.num_features + (32 if self.proj else n_hc)
        self.head = (nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, NUM_CLASSES))
                     if n_hc == 0 else
                     nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU(),
                                   nn.Linear(128, NUM_CLASSES)))

    def train(self, mode=True):
        super().train(mode)
        for m in self.frozen:  # frozen stages keep their ImageNet BatchNorm statistics
            m.eval()
        return self

    def forward(self, x, h):
        z = self.backbone(x)
        if h is None:
            return self.head(z)
        return self.head(torch.cat([z, self.proj(h) if self.proj else h], 1))


def run(crops, D, tr, te, hc_cols, unfreeze, weighted, project, seed):
    set_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    model = Net(len(hc_cols), unfreeze, project).to(DEV)
    cfg = timm.data.resolve_data_config({}, model=model.backbone)
    mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
    H = None
    if hc_cols:
        sc = StandardScaler().fit(D.loc[tr, hc_cols])
        H = torch.tensor(sc.transform(D[hc_cols]), dtype=torch.float32, device=DEV)
    y_np = D["class"].values
    y = torch.tensor(y_np, device=DEV)
    w = None
    if weighted:
        counts = np.bincount(y_np[tr], minlength=NUM_CLASSES)
        w = torch.tensor(counts.sum() / (NUM_CLASSES * counts), dtype=torch.float32, device=DEV)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    tr_idx, te_idx = np.flatnonzero(tr), np.flatnonzero(te)
    rng = np.random.RandomState(seed)
    for ep in range(EPOCHS):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), len(tr_idx) // BATCH):
            b = np.sort(b)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(to_tensor(crops[b], mean, std, True), None if H is None else H[b])
                loss = nn.functional.cross_entropy(out.float(), y[b], weight=w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        print(f"    epoch {ep + 1}/{EPOCHS} loss {loss.item():.3f}", flush=True)
    model.eval()
    plain, tta = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in np.array_split(te_idx, max(1, len(te_idx) // 128)):
            x = to_tensor(crops[b], mean, std, False)
            h = None if H is None else H[b]
            p = model(x, h).float().softmax(1)
            plain.append(p.argmax(1).cpu().numpy())
            tta.append(((p + model(x.flip(3), h).float().softmax(1)) / 2).argmax(1).cpu().numpy())
    return np.concatenate(plain), np.concatenate(tta)


def main():
    D, _ = load_features()
    tr, te = train_test_masks(D)
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    crops = {False: load_crops(D), True: load_context_crops(D)}
    y_te = D.loc[te, "class"].values
    out_f, pred_f = RES / "tweaks_per_seed.csv", RES / "tweaks_preds.npz"
    rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
    preds = dict(np.load(pred_f)) if pred_f.exists() else {}
    for label, (use_hc, unf, wl, proj, ctx, seeds) in VARIANTS.items():
        for seed in seeds:
            if f"{label}|{seed}" in preds:
                continue
            print(f"{label} seed {seed}", flush=True)
            p, p_tta = run(crops[ctx], D, tr, te, sel if use_hc else [], unf, wl, proj, seed)
            preds[f"{label}|{seed}"] = p
            rows.append({"experiment": label, "seed": seed, **metrics(y_te, p)})
            if ctx:  # T5 is evaluation-only, so it reuses the same trained model
                tta_label = "T1-T5 + flip TTA (final)" if use_hc else "CNN only + T1,T2,T4,T5"
                preds[f"{tta_label}|{seed}"] = p_tta
                rows.append({"experiment": tta_label, "seed": seed, **metrics(y_te, p_tta)})
            pd.DataFrame(rows).to_csv(out_f, index=False)
            np.savez(pred_f, **preds)
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("experiment", "seed")]
    g = df.groupby("experiment", sort=False)[num]
    g.mean().round(4).join(g.std().round(4), rsuffix="_std").reset_index().to_csv(RES / "tweaks.csv", index=False)
    print(g.mean()[["accuracy", "macro_f1", "weighted_f1"]].round(4))

    groups = D.loc[te, "group"].values
    pa = np.stack([preds[f"CNN only + T1,T2,T4,T5|{s}"] for s in SEEDS])
    pb = np.stack([preds[f"T1-T5 + flip TTA (final)|{s}"] for s in SEEDS])
    sig = {"final_vs_cnn_only_bootstrap": cluster_bootstrap(y_te, pa, pb, groups),
           "final_vs_cnn_only_mcnemar_seed42": mcnemar_test(y_te, pa[0], pb[0])}
    json.dump(sig, open(RES / "tweaks_significance.json", "w"), indent=2)
    print(json.dumps(sig, indent=2))


if __name__ == "__main__":
    main()
