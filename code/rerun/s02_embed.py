"""Step 2: frozen ImageNet backbones -> cached embeddings of the cropped lesion ROI (manuscript §3.6.1).

Also caches (a) full-image MobileNetV2 embeddings, to quantify the original protocol, and
(b) embeddings + handcrafted features of perturbed test ROIs for the robustness analysis.
"""
import sys

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Dataset

from common import EMB, OUT, load_features, train_test_masks
from s01_extract import handcrafted

BACKBONES = {
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k",
    "vit_base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}
PERTURB = ["brightness", "blur", "jpeg"]


def perturb(rgb, kind):
    if kind == "brightness":
        return np.clip(rgb.astype(np.float32) * 0.7, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(rgb, (5, 5), 1.5)
    if kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return rgb


class Crops(Dataset):
    def __init__(self, df, mean, std, full_image=False, kind=None):
        self.df, self.full, self.kind = df.reset_index(drop=True), full_image, kind
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        crop = img if self.full else img[r.y1:r.y2 + 1, r.x1:r.x2 + 1]
        crop = perturb(crop, self.kind)
        x = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return torch.from_numpy(((x - self.mean) / self.std).transpose(2, 0, 1))


@torch.no_grad()
def embed(model, ds, dev):
    out = []
    for xb in DataLoader(ds, batch_size=64, num_workers=4):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(model(xb.to(dev)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df, _ = load_features()
    _, te = train_test_masks(df)
    names = sys.argv[1:] or list(BACKBONES)
    for name in names:
        model = timm.create_model(BACKBONES[name], pretrained=True, num_classes=0).eval().to(dev)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean, std = cfg["mean"], cfg["std"]
        if not (EMB / f"{name}.npy").exists():
            np.save(EMB / f"{name}.npy", embed(model, Crops(df, mean, std), dev))
        for kind in PERTURB:
            f = EMB / f"{name}_test_{kind}.npy"
            if not f.exists():
                np.save(f, embed(model, Crops(df[te], mean, std, kind=kind), dev))
        if name == "mobilenetv2" and not (EMB / "mobilenetv2_fullimage.npy").exists():
            np.save(EMB / "mobilenetv2_fullimage.npy", embed(model, Crops(df, mean, std, full_image=True), dev))
        print(name, "done", np.load(EMB / f"{name}.npy").shape, flush=True)
        del model
        torch.cuda.empty_cache()

    f = OUT / "features_test_perturbed.csv"
    if not f.exists():
        rows = []
        for kind in PERTURB:
            for r in df[te].itertuples():
                img = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
                rec = handcrafted(perturb(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1], kind))
                rec.update(perturbation=kind, row=r.Index)
                rows.append(rec)
        pd.DataFrame(rows).to_csv(f, index=False)
        print("perturbed test features saved")


if __name__ == "__main__":
    main()
