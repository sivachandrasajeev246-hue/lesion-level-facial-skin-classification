"""Step 33: inference / training cost of the pipeline (reviewer: do the gains justify the complexity?).

Per model (built through s12_train.Net from s12_configs, random weights): total + trainable parameters, FLOPs per
lesion (torch FlopCounterMode, batch 1, both crops + handcrafted head; FLOPs = 2 x MACs) and latency per lesion
(warm-up, then median of --runs runs at batch 1 and batch 64, fp32, no TTA). Plus the non-CNN parts per lesion on CPU:
s01 colour/GLCM features, s09 SAM masks (amortised over the mean ROIs per photo), s10 crops + geometry/shape/contrast
features, the s13 set-transformer context model; and the one-off GWO-PSO selection (s03), read from its outputs.

  python s33_cost.py                 CPU only (CUDA hidden)       -> outputs/results/cost.csv (+ markdown table)
  python s33_cost.py --gpu           CPU and CUDA columns
  python s33_cost.py --gpu --no-cpu  CUDA columns only; CPU columns kept from the existing cost.csv
Options: --runs N (default 100), --threads N (CPU threads, default torch's), --no-sam.
"""
import os
import sys

GPU, NO_CPU, NO_SAM = "--gpu" in sys.argv, "--no-cpu" in sys.argv, "--no-sam" in sys.argv
if not GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never touch the GPU unless asked ("" still reports a device here)
arg = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
RUNS = arg("--runs", 100)

import glob
import json
import pickle
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

assert GPU or not torch.cuda.is_available(), "CUDA still visible on a CPU-only run"

import s12_train as S
from common import OUT
from skimage.measure import regionprops

from s01_extract import handcrafted
from s09_masks import load_mask
from s10_inputs import colour_stats, mask_in, win13, win25
from s12_configs import CONFIGS

if "--threads" in sys.argv:
    torch.set_num_threads(arg("--threads", 0))
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})  # cost does not depend on weights
RES = OUT / "results"
ROWS_PER_PHOTO = 5.65  # mean ROIs per photo in features.csv (15,129 ROIs / 2,677 photos); recomputed in main()
MODELS = [("Improved MobileNetV2 (main)", "c2_caug", None), ("MobileNetV2, no handcrafted", "fx_nohc", None),
          ("EfficientNet-B0", None, "efficientnet_b0"), ("DINOv2-S", None, "dinov2_s"),
          ("ConvNeXt-T", None, "convnext_tiny"), ("Swin-T", None, "swin_t")]


def bench(fn, sync=lambda: None, runs=RUNS, warm=10):
    """Median wall time (ms) of fn() after warm-up."""
    for _ in range(warm):
        fn()
    sync()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        sync()
        t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t))


def backbone_cfg(b):
    """Prefer an existing dual-crop config with this backbone (keeps its freeze_frac); else c2_caug + backbone."""
    for k, c in sorted(CONFIGS.items(), key=lambda kv: not kv[0].startswith("bb_")):  # s34 bb_* configs first
        if c.get("backbone") == b and c.get("rgb2") and not c.get("limit") and not c.get("sources"):
            return k, c
    return f"c2_caug+{b}", dict(CONFIGS["c2_caug"], backbone=b)


def n_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6, sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6


def model_row(label, name, cfg, devices):
    cfg = {**S.DEFAULT, **cfg}
    n_hc = len(S.hc_matrix(cfg, None, slice(None))[1])
    net = S.Net(cfg, n_hc).eval()
    tot, trn = n_params(net)
    row = dict(part=label, config=name, params_M=round(tot, 2), trainable_M=round(trn, 2), n_hc=n_hc)
    mk = lambda b, dev: (torch.randn(b, 3, cfg["res"], cfg["res"], device=dev),
                         torch.randn(b, n_hc, device=dev) if n_hc else None,
                         torch.randn(b, 3, cfg["res"], cfg["res"], device=dev) if cfg["rgb2"] else None)
    with torch.no_grad():  # not inference_mode: FlopCounterMode counts nothing there
        x, h, x2 = mk(1, "cpu")
        with FlopCounterMode(display=False) as fc:
            net(x, h, x2)
        row["gflops"] = round(fc.get_total_flops() / 1e9, 3)
        for dev in devices:
            net = net.to(dev)
            sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
            for b in (1, 64):
                x, h, x2 = mk(b, dev)
                row[f"{dev}_b{b}_ms"] = round(bench(lambda: net(x, h, x2), sync) / b, 3)
    row["note"] = f"{'dual crop, ' if cfg['rgb2'] else ''}{n_hc} handcrafted; eval uses flip TTA (x2)"
    return row


def handcrafted_rows(df, n=100):
    """s01 colour/GLCM, s10 crops + geometry/shape/contrast (given the SAM mask), timed per ROI on real photos."""
    rng = np.random.RandomState(0)
    photos = rng.choice(df.image_path.unique(), 30, replace=False)
    sub = df[df.image_path.isin(photos)].head(n)
    masks = pickle.load(open(OUT / "masks.pkl", "rb"))
    imgs = {p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sub.image_path.unique()}
    t01, t10 = [], []
    for r in sub.itertuples():
        img = imgs[r.image_path]
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        handcrafted(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1])
        t1 = time.perf_counter()
        for win in (win13(r, h, w), win25(r, h, w)):  # the two CNN crops
            x1, y1, x2, y2 = win
            cv2.resize(img[y1:y2, x1:x2], (224, 224))
        rw = (max(0, r.x1 - (r.x2 - r.x1 + 1)), max(0, r.y1 - (r.y2 - r.y1 + 1)),
              min(w, r.x2 + (r.x2 - r.x1 + 2)), min(h, r.y2 + (r.y2 - r.y1 + 2)))
        les = mask_in(masks[r.Index], rw)
        ring = ~cv2.dilate(les.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        for p in regionprops(les.astype(np.uint8)):
            p.eccentricity, p.solidity, p.perimeter
        colour_stats(img[rw[1]:rw[3], rw[0]:rw[2]], les, ring)
        t10.append(time.perf_counter() - t1)
        t01.append(t1 - t0)
    ms = lambda t: round(1e3 * float(np.median(t)), 3)
    return [dict(part="s01 colour moments + GLCM (36 feats)", config="handcrafted()", cpu_b1_ms=ms(t01),
                 note=f"median of {len(t01)} real ROIs, 1 thread (numpy/skimage); only 7 are used (GWO-PSO)"),
            dict(part="s10 crops + geom/shape/contrast feats", config="s10_inputs", cpu_b1_ms=ms(t10),
                 note=f"median of {len(t10)} ROIs; needs the SAM mask; mask unpacking excluded")]


def sam_row(df, n_photos=3):
    from transformers import SamModel, SamProcessor
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    sam = SamModel.from_pretrained("facebook/sam-vit-base").eval()
    tot, _ = n_params(sam)
    groups = list(df.groupby("image_path", sort=False))
    rng = np.random.RandomState(1)
    pick = [groups[i] for i in rng.choice(len(groups), n_photos + 1, replace=False)]
    times, rois = [], 0
    with torch.no_grad():  # not inference_mode: FlopCounterMode counts nothing there
        for k, (path, rows) in enumerate(pick):
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            inp = proc(img, return_tensors="pt")
            if k == 1:
                with FlopCounterMode(display=False) as fc:
                    emb = sam.get_image_embeddings(inp["pixel_values"])
                gf = fc.get_total_flops() / 1e9
            else:
                emb = sam.get_image_embeddings(inp["pixel_values"])
            boxes = torch.tensor(rows[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32)[None] * 1024 / max(h, w)
            out = sam(image_embeddings=emb, input_boxes=boxes, multimask_output=False)
            proc.image_processor.post_process_masks(out.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])
            if k:  # first photo = warm-up
                times.append(time.perf_counter() - t0)
                rois += len(rows)
    per_photo = 1e3 * float(np.mean(times))
    return dict(part="s09 SAM ViT-B masks (per photo / ROIs)", config="facebook/sam-vit-base", params_M=round(tot, 2),
                trainable_M=0.0, gflops=round(gf / ROWS_PER_PHOTO, 3), cpu_b1_ms=round(per_photo / ROWS_PER_PHOTO, 3),
                note=f"{per_photo:.0f} ms/photo on CPU fp32 (mean of {n_photos} photos, {rois} ROIs), amortised over "
                     f"{ROWS_PER_PHOTO:.2f} ROIs/photo; encoder GFLOPs/photo {gf:.0f}; pipeline ran it on GPU fp16")


def context_rows(devices, L=6):
    """s13 set transformer (main context member v2_ctx_set_s_sog) on frozen DINOv2-S embeddings of both crops."""
    import s13_context as C
    cfg = {**C.DEFAULT, **C.CONFIGS["v2_ctx_set_s_sog"]}
    groups = json.load(open(OUT / "features_v2_groups.json"))
    n_tab = sum(len(groups[t]) for t in cfg["tabular"] + ["photoctx"])
    d_emb = 2 * timm.create_model(S.BACKBONES["dinov2_s"], num_classes=0, img_size=224).num_features
    net = C.SetNet(cfg, d_emb + n_tab, 0).eval()
    tot, trn = n_params(net)
    row = dict(part="s13 set transformer (context head only)", config="v2_ctx_set_s_sog", params_M=round(tot, 3),
               trainable_M=round(trn, 3), n_hc=n_tab)
    with torch.no_grad():  # not inference_mode: FlopCounterMode counts nothing there
        x, pad = torch.randn(1, L, d_emb + n_tab), torch.zeros(1, L, dtype=torch.bool)
        with FlopCounterMode(display=False) as fc:
            net(x, pad)
        row["gflops"] = round(fc.get_total_flops() / 1e9 / L, 5)
        for dev in devices:
            net = net.to(dev)
            sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
            for b in (1, 64):  # b lesions = ceil(b / L) photos of L ROIs
                P = -(-b // L)
                x, pad = torch.randn(P, L, d_emb + n_tab, device=dev), torch.zeros(P, L, dtype=torch.bool, device=dev)
                row[f"{dev}_b{b}_ms"] = round(bench(lambda: net(x, pad), sync) / (P * L), 4)
    row["note"] = (f"photo of {L} ROI tokens, {d_emb}-d DINOv2-S (2 crops, frozen) + {n_tab} tabular; add the frozen "
                   f"DINOv2-S embedder (no-head row of DINOv2-S, ~same cost) and handcrafted/SAM rows; "
                   f"final context ensemble = 3 members (2x DINOv2-S, 1x ConvNeXt-T)")
    return [row]


def gwo_row():
    fs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(str(OUT / "feature_selection" / "*.json"))}
    main = fs["hybrid_bal_wf1"]
    others = ", ".join(f"{k} {v['minutes']} min" for k, v in fs.items() if "minutes" in v and k != "hybrid_bal_wf1")
    return dict(part="s03 GWO-PSO selection (one-off, training)", config="hybrid_bal_wf1",
                cpu_b1_ms=None, train_min=main["minutes"],
                note=f"read from outputs/feature_selection (not re-run): {main['minutes']} min, "
                     f"{main['unique_evaluations']} fitness evals (3-fold RF), {main['n_selected']} features kept; "
                     f"other variants: {others}; zero cost at inference")


def main():
    global ROWS_PER_PHOTO
    df = pd.read_csv(OUT / "features.csv")
    ROWS_PER_PHOTO = len(df) / df.image_path.nunique()
    devices = ([] if NO_CPU else ["cpu"]) + (["cuda"] if GPU else [])
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}, devices {devices}, runs {RUNS}", flush=True)
    rows = []
    for label, name, bb in MODELS:
        try:
            name, cfg = (name, CONFIGS[name]) if name else backbone_cfg(bb)
            rows.append(model_row(label, name, cfg, devices))
        except Exception as e:  # backbone not (yet) in s12_train.BACKBONES etc.
            print(f"  skip {label}: {type(e).__name__}: {e}", flush=True)
            continue
        print("  ", rows[-1], flush=True)
    rows += context_rows(devices)
    if not NO_CPU:
        rows += handcrafted_rows(df)
        if not NO_SAM:
            rows.append(sam_row(df))
    rows.append(gwo_row())
    out = pd.DataFrame(rows)
    out["threads"] = torch.get_num_threads()
    path = RES / "cost.csv"
    if NO_CPU and path.exists():  # keep earlier CPU columns, add / replace the CUDA ones
        old = pd.read_csv(path).set_index("part")
        new = out.set_index("part")
        for c in [c for c in new if c.startswith("cuda_")]:
            old[c] = new[c]
        out = old.reset_index()
    cols = ["part", "config", "params_M", "trainable_M", "n_hc", "gflops", "cpu_b1_ms", "cpu_b64_ms",
            "cuda_b1_ms", "cuda_b64_ms", "train_min", "threads", "note"]
    out = out[[c for c in cols if c in out]]
    out.to_csv(path, index=False)
    print(f"\n-> {path}  (ms per lesion; b64 = batch of 64 lesions / 64)\n")
    t = out.drop(columns=["note", "threads"])
    t = t.astype(object).where(t.notna(), "")
    print("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns))
    for r in t.itertuples(index=False):
        print("| " + " | ".join(map(str, r)) + " |")


if __name__ == "__main__":
    main()
