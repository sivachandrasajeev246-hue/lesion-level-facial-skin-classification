"""Step 9 (Phase 1.2): box-prompted lesion masks with SAM (facebook/sam-vit-base, fp16).

The image encoder runs once per photo; all boxes of that photo are decoded from the cached embedding.
Per ROI we keep the mask inside a window of 3x the box (enough for every crop used later), plus quality
stats. Masks with low SAM IoU, almost empty, or mostly outside the box fall back to the inscribed ellipse.
Outputs: outputs/masks.pkl (list of (wx1, wy1, bool array) per ROI, row order of features.csv),
         outputs/masks_meta.csv
"""
import pickle

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import SamModel, SamProcessor

from common import OUT

WIN, IOU_MIN, FILL_MIN, INSIDE_MIN = 3.0, 0.70, 0.08, 0.5


def window(r, h, w):
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    hw, hh = (r.x2 - r.x1 + 1) * WIN / 2, (r.y2 - r.y1 + 1) * WIN / 2
    return max(0, int(cx - hw)), max(0, int(cy - hh)), min(w, int(np.ceil(cx + hw))), min(h, int(np.ceil(cy + hh)))


@torch.no_grad()
def main():
    df = pd.read_csv(OUT / "features.csv")
    dev = "cuda"
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    model = SamModel.from_pretrained("facebook/sam-vit-base").to(dev).half().eval()
    masks, meta = [None] * len(df), []
    for n, (path, rows) in enumerate(df.groupby("image_path", sort=False)):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        inp = proc(img, return_tensors="pt")
        emb = model.get_image_embeddings(inp["pixel_values"].to(dev).half())
        scale = 1024 / max(h, w)
        for start in range(0, len(rows), 32):
            chunk = rows.iloc[start:start + 32]
            boxes = torch.tensor(chunk[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32)[None] * scale
            out = model(image_embeddings=emb, input_boxes=boxes.to(dev).half(), multimask_output=False)
            pm = proc.image_processor.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"],
                                                         inp["reshaped_input_sizes"])[0][:, 0].numpy()
            ious = out.iou_scores.float().cpu().numpy()[0, :, 0]
            for r, m, iou in zip(chunk.itertuples(), pm, ious):
                box = np.zeros_like(m)
                box[r.y1:r.y2 + 1, r.x1:r.x2 + 1] = True
                area, inside = m.sum(), (m & box).sum()
                fill = inside / box.sum()
                frac_in = inside / max(area, 1)
                fallback = iou < IOU_MIN or fill < FILL_MIN or frac_in < INSIDE_MIN
                if fallback:
                    m = np.zeros_like(m, dtype=np.uint8)
                    cv2.ellipse(m, (((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2), (r.x2 - r.x1 + 1, r.y2 - r.y1 + 1), 0),
                                1, -1)  # inscribed ellipse (RotatedRect form takes full width/height)
                    m = m.astype(bool)
                wx1, wy1, wx2, wy2 = window(r, h, w)
                masks[r.Index] = (wx1, wy1, np.packbits(m[wy1:wy2, wx1:wx2], axis=None), (wy2 - wy1, wx2 - wx1))
                meta.append({"row": r.Index, "sam_iou": round(float(iou), 4), "fill": round(float(fill), 4),
                             "frac_in_box": round(float(frac_in), 4), "fallback": bool(fallback)})
        if n % 200 == 0:
            print(f"{n} photos, {len(meta)} ROIs, fallback {np.mean([x['fallback'] for x in meta]):.1%}", flush=True)
    pickle.dump(masks, open(OUT / "masks.pkl", "wb"))
    meta = pd.DataFrame(meta).sort_values("row")
    meta.to_csv(OUT / "masks_meta.csv", index=False)
    meta["class"] = df["class"].values[meta["row"]]
    print(meta.groupby("class")[["sam_iou", "fill", "fallback"]].mean().round(3))


def load_mask(entry):
    """Unpack one ROI mask -> (wx1, wy1, bool array)."""
    wx1, wy1, bits, shape = entry
    return wx1, wy1, np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)


if __name__ == "__main__":
    main()
