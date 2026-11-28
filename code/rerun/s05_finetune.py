"""Step 5: end-to-end fine-tuned baselines on ROI crops (reviewer concern 3), CNN-only vs fusion.

Usage: python s05_finetune.py mobilenetv2 efficientnet_b0 convnext_tiny
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from common import OUT, load_features, set_seed, train_test_masks, NUM_CLASSES
from s02_embed import BACKBONES
from s04_models import RES, metrics

FT_SEEDS = [42, 52, 62]
EPOCHS, BATCH, LR = 15, 32, 1e-4
DEV = "cuda"


def load_crops(df):
    cache = OUT / "crops224.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    arr = np.zeros((len(df), 224, 224, 3), np.uint8)
    last, img = None, None
    for i, r in enumerate(df.itertuples()):
        if r.image_path != last:
            img, last = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB), r.image_path
        arr[i] = cv2.resize(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1], (224, 224), interpolation=cv2.INTER_LINEAR)
    np.save(cache, arr)
    return np.load(cache, mmap_mode="r")


class Net(nn.Module):
    def __init__(self, name, n_hc):
        super().__init__()
        self.backbone = timm.create_model(BACKBONES[name], pretrained=True, num_classes=0)
        d = self.backbone.num_features + n_hc
        self.head = (nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, NUM_CLASSES))
                     if n_hc == 0 else
                     nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU(),
                                   nn.Linear(128, NUM_CLASSES)))

    def forward(self, x, h):
        z = self.backbone(x)
        return self.head(z if h is None else torch.cat([z, h], 1))


def to_tensor(batch, mean, std, flip):
    # .contiguous(): permute alone leaves an NHWC-strided tensor, which hits a very slow cuDNN path
    x = torch.from_numpy(np.ascontiguousarray(batch)).to(DEV).permute(0, 3, 1, 2).contiguous().float() / 255
    if flip:
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=DEV) < 0.5, x.flip(3), x)
    return (x - mean) / std


def run(name, crops, D, tr, te, hc_cols, seed):
    set_seed(seed)
    # deterministic cuDNN makes depthwise-conv backward ~10x slower; seeds stay fixed, kernels may vary slightly
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    model = Net(name, len(hc_cols)).to(DEV)
    cfg = timm.data.resolve_data_config({}, model=model.backbone)
    mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
    H = None
    if hc_cols:
        sc = StandardScaler().fit(D.loc[tr, hc_cols])
        H = torch.tensor(sc.transform(D[hc_cols]), dtype=torch.float32, device=DEV)
    y = torch.tensor(D["class"].values, device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler()
    tr_idx, te_idx = np.flatnonzero(tr), np.flatnonzero(te)
    rng = np.random.RandomState(seed)
    for ep in range(EPOCHS):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), len(tr_idx) // BATCH):
            b = np.sort(b)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(
                    model(to_tensor(crops[b], mean, std, True), None if H is None else H[b]), y[b])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        print(f"    epoch {ep + 1}/{EPOCHS} loss {loss.item():.3f}", flush=True)
    model.eval()
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in np.array_split(te_idx, max(1, len(te_idx) // 128)):
            preds.append(model(to_tensor(crops[b], mean, std, False), None if H is None else H[b]).argmax(1).cpu().numpy())
    return metrics(D.loc[te, "class"].values, np.concatenate(preds))


def main():
    D, _ = load_features()
    tr, te = train_test_masks(D)
    crops = load_crops(D)
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    out_f = RES / "finetune_per_seed.csv"
    rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
    done = {(r["experiment"], r["seed"]) for r in rows}
    for name in sys.argv[1:]:
        for label, cols in [(f"{name} fine-tuned CNN only", []), (f"{name} fine-tuned + GWO-PSO", sel)]:
            for seed in FT_SEEDS:
                if (label, seed) in done:
                    continue
                print(f"{label} seed {seed}", flush=True)
                rows.append({"experiment": label, "seed": seed, **run(name, crops, D, tr, te, cols, seed)})
                pd.DataFrame(rows).to_csv(out_f, index=False)
                torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("experiment", "seed")]
    g = df.groupby("experiment", sort=False)[num]
    g.mean().round(4).join(g.std().round(4), rsuffix="_std").reset_index().to_csv(RES / "finetune.csv", index=False)
    print(g.mean()[["accuracy", "macro_f1", "weighted_f1"]].round(4))


if __name__ == "__main__":
    main()
