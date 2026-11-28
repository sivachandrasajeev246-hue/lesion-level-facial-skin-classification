"""Step 23: external test on the Facial Skin cohort (external/, built by s17; test-only, never used for training).

Each photo is resized (stretched) to 640x640, as the Roboflow export did with our photos, so box sizes and geometry
features are on the training scale. Classes are mapped with external/cohort/label_map.json; whiteheads count as acne
only in the "main+whiteheads" sensitivity subset. Every input the final models consume is rebuilt with the same code
as for our data (s01 handcrafted + ITA, s09 SAM box masks with ellipse fallback, s10 crops / contrast / shape /
geometry features, s11 frozen embeddings), CPU only.

  python s23_external.py prepare          -> external/outputs/{rois.csv, features_v2.csv, masks_meta.csv,
                                              crops_*.npy, emb/*.npy}
  python s23_external.py prereg           -> external/results/external_preregistration.json (before any evaluation)
  python s23_external.py evaluate v1|v2   -> external/results/external_<set>_models.csv (once per model set),
                                              external_<set>_{preds.npz, classes.csv, extra.csv}
  python s23_external.py rescore v1|v2    -> external_<set>_{classes,extra}.csv of an evaluated set (per-class P/R/F1,
                                              coarse 3-group and label-agreement-restricted macro-F1); v1 predates
                                              saved predictions, so they are regenerated on CPU (preds_rerun.npz)
Models: the pre-registered finals of s14 (v1) or s22 (v2), loaded from Checkpoints/final (scalers refit on the
member's own training rows), plus the frozen paper model and its CNN-only ablation (s04 heads, retrained on the
set's training split). T1-T5 is not evaluated: its fine-tuned weights were never saved.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from skimage.measure import regionprops
from sklearn.preprocessing import StandardScaler

from common import CLASSES, EMB, OUT, ROOT, SEEDS, apply_split
from s01_extract import handcrafted, ita, read_boxes
from s09_masks import FILL_MIN, INSIDE_MIN, IOU_MIN, window
from s10_inputs import S, colour_stats, mask_in, shades_of_gray, win13, win25

torch.set_num_threads(4)
EXT = ROOT / "external"
SRC = EXT / "data" / "facial_skin_ycphacks"
XO, XR = EXT / "outputs", EXT / "results"
XO.mkdir(exist_ok=True)
XR.mkdir(exist_ok=True)
(XO / "emb").mkdir(exist_ok=True)
SIDE = 640
LABEL_MAP = json.load(open(EXT / "cohort" / "label_map.json"))
PREREG_FILE = XR / "external_preregistration.json"
EMBEDS = {"mobilenetv2": ["tight"], "dinov2_s": ["tight13", "ctx25"], "convnext_tiny": ["tight13", "ctx25"]}
FROZEN, A1 = "Paper model, frozen (Full)", "Paper model, frozen CNN-only (A1)"
SUBSETS = {"main": "non-ACNE04 photos (headline)", "acne04": "ACNE04 clinical photos (possible patient overlap)",
           "all": "both", "main+whiteheads": "main, with whitehead boxes added as acne (sensitivity)"}


def load_photo(path):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- prepare
def roi_table():
    names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
    kept = pd.read_csv(EXT / "cohort" / "kept_images.csv")
    acne04 = {Path(f).name: bool(v) for f, v in zip(kept.file, kept.acne04_source)}
    rows = []
    for p in sorted((SRC / "images").iterdir()):
        for c, x1, y1, x2, y2 in read_boxes(p, SIDE, SIDE):
            src = names[c]
            cls = LABEL_MAP["map"].get(src) or LABEL_MAP["sensitivity_only"].get(src)
            if cls is None:
                continue
            rows.append({"image_path": str(p), "group": p.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "class": CLASSES.index(cls), "source_class": src, "roi_w": x2 - x1, "roi_h": y2 - y1,
                         "subset": "acne04" if acne04[p.name] else "main",
                         "whitehead_variant": src in LABEL_MAP["sensitivity_only"]})
    return pd.DataFrame(rows)


@torch.no_grad()
def sam_masks(df):
    """s09 (fp32, GPU if visible else CPU): one image embedding per photo, all its boxes decoded from it."""
    from transformers import SamModel, SamProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    model = SamModel.from_pretrained("facebook/sam-vit-base").eval().to(dev)
    masks, meta = [None] * len(df), []
    t0 = time.time()
    for n, (path, rows) in enumerate(df.groupby("image_path", sort=False)):
        img = load_photo(path)
        h, w = img.shape[:2]
        inp = proc(img, return_tensors="pt")
        emb = model.get_image_embeddings(inp["pixel_values"].to(dev))
        scale = 1024 / max(h, w)
        for start in range(0, len(rows), 32):
            chunk = rows.iloc[start:start + 32]
            boxes = torch.tensor(chunk[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32, device=dev)[None] * scale
            out = model(image_embeddings=emb, input_boxes=boxes, multimask_output=False)
            pm = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"],
                                                         inp["reshaped_input_sizes"])[0][:, 0].numpy()
            ious = out.iou_scores.cpu().numpy()[0, :, 0]
            for r, m, iou in zip(chunk.itertuples(), pm, ious):
                box = np.zeros_like(m)
                box[r.y1:r.y2 + 1, r.x1:r.x2 + 1] = True
                area, inside = m.sum(), (m & box).sum()
                fill, frac_in = inside / box.sum(), inside / max(area, 1)
                fallback = iou < IOU_MIN or fill < FILL_MIN or frac_in < INSIDE_MIN
                if fallback:
                    m = np.zeros_like(m, dtype=np.uint8)
                    cv2.ellipse(m, (((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2), (r.x2 - r.x1 + 1, r.y2 - r.y1 + 1), 0),
                                1, -1)
                    m = m.astype(bool)
                wx1, wy1, wx2, wy2 = window(r, h, w)
                masks[r.Index] = (wx1, wy1, np.packbits(m[wy1:wy2, wx1:wx2], axis=None), (wy2 - wy1, wx2 - wx1))
                meta.append({"row": r.Index, "sam_iou": round(float(iou), 4), "fill": round(float(fill), 4),
                             "frac_in_box": round(float(frac_in), 4), "fallback": bool(fallback)})
        if n % 25 == 0:
            print(f"  SAM {n} photos, {time.time() - t0:.0f}s", flush=True)
    return masks, pd.DataFrame(meta).sort_values("row").set_index("row")


def crops_and_features(df, masks, mmeta):
    """s01 handcrafted + ITA, s02/s06/s10 crops, s10 geometry / shape / contrast / SoG features."""
    N = len(df)
    mm = lambda name: np.lib.format.open_memmap(XO / f"crops_{name}.npy", "w+", np.uint8, (N, S, S, 3))
    c_tight, c_t13, c_ctx = mm("tight"), mm("tight13"), mm("ctx25")
    hand, v2 = [None] * N, [None] * N
    rs = lambda a: cv2.resize(a, (S, S), interpolation=cv2.INTER_LINEAR)
    for path, grp in df.groupby("image_path", sort=False):
        img = load_photo(path)
        h, w = img.shape[:2]
        sog = shades_of_gray(img)
        for r in grp.itertuples():
            i = r.Index
            hand[i] = {"ita": ita(img, r.x1, r.y1, r.x2, r.y2), **handcrafted(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1])}
            c_tight[i] = rs(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1])
            x1, y1, x2, y2 = win13(r, h, w)
            c_t13[i] = rs(img[y1:y2, x1:x2])
            wx = win25(r, h, w)
            c_ctx[i] = rs(img[wx[1]:wx[3], wx[0]:wx[2]])
            rw = (max(0, r.x1 - (r.x2 - r.x1 + 1)), max(0, r.y1 - (r.y2 - r.y1 + 1)),
                  min(w, r.x2 + (r.x2 - r.x1 + 2)), min(h, r.y2 + (r.y2 - r.y1 + 2)))
            les = mask_in(masks[i], rw)
            ring = ~cv2.dilate(les.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            rec = {"box_w": r.x2 - r.x1 + 1, "box_h": r.y2 - r.y1 + 1,
                   "box_logarea": np.log((r.x2 - r.x1 + 1) * (r.y2 - r.y1 + 1)),
                   "box_aspect": (r.x2 - r.x1 + 1) / (r.y2 - r.y1 + 1),
                   "box_cx": (r.x1 + r.x2) / 2 / w, "box_cy": (r.y1 + r.y2) / 2 / h,
                   "shape_fill": mmeta.at[i, "fill"], "shape_sam_iou": mmeta.at[i, "sam_iou"],
                   "shape_fallback": float(mmeta.at[i, "fallback"])}
            props = regionprops(les.astype(np.uint8))
            if props:
                p = props[0]
                rec.update(shape_ecc=p.eccentricity, shape_solidity=p.solidity,
                           shape_compact=p.perimeter ** 2 / max(p.area, 1) / (4 * np.pi))
            for prefix, src in (("con", img[rw[1]:rw[3], rw[0]:rw[2]]), ("sog", sog[rw[1]:rw[3], rw[0]:rw[2]])):
                st = colour_stats(src, les, ring)
                if st:
                    rec.update({f"{prefix}_{k}": v for k, v in st.items()})
            v2[i] = rec
    for a in (c_tight, c_t13, c_ctx):
        a.flush()
    H = pd.DataFrame(hand)
    feat_cols = [c for c in H.columns if c.startswith(("R_", "G_", "B_", "L_", "a_", "b_", "glcm_"))]
    H[feat_cols] = H[feat_cols].fillna(0.0)  # as s01
    ours = pd.read_csv(OUT / "features_v2.csv")
    F = pd.DataFrame(v2).reindex(columns=[c for c in ours.columns if not c.startswith("ctx_")])
    F = F.fillna(ours.median(numeric_only=True))  # s10 fills with the median of our features
    sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
    for c in sel:
        F[c] = H[c].values
    return H, F


@torch.no_grad()
def embeddings():
    """s02 (mobilenetv2, tight crop) and s11 (dinov2_s / convnext_tiny, tight13 / ctx25) pooled features, fp32."""
    import timm
    from s11_screen import BB
    for name, inputs in EMBEDS.items():
        kw = {"img_size": 224} if "dinov2" in name else {}
        model = timm.create_model(BB[name], pretrained=True, num_classes=0, **kw).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        mean, std = (torch.tensor(cfg[k]).view(1, 3, 1, 1) for k in ("mean", "std"))
        for inp in inputs:
            X = np.load(XO / f"crops_{inp}.npy", mmap_mode="r")
            out = []
            for s in range(0, len(X), 64):
                x = torch.from_numpy(np.ascontiguousarray(X[s:s + 64])).permute(0, 3, 1, 2).float() / 255
                out.append(model.forward_head(model.forward_features((x - mean) / std), pre_logits=True).numpy())
            np.save(XO / "emb" / f"{name}__{inp}.npy", np.concatenate(out).astype(np.float32))
            print(f"  emb {name}__{inp}", flush=True)


def prepare():
    t0 = time.time()
    df = roi_table()
    print(f"ROIs {len(df)} in {df.image_path.nunique()} photos", flush=True)
    print(pd.crosstab([df.whitehead_variant, df["class"].map(dict(enumerate(CLASSES)))], df.subset), flush=True)
    masks, mmeta = sam_masks(df)
    mmeta.to_csv(XO / "masks_meta.csv")
    print(f"SAM done {time.time() - t0:.0f}s, fallback {mmeta.fallback.mean():.1%}", flush=True)
    H, F = crops_and_features(df, masks, mmeta)
    pd.concat([df, H], axis=1).to_csv(XO / "rois.csv", index=False)
    F.to_csv(XO / "features_v2.csv", index=False)
    print(f"features done {time.time() - t0:.0f}s | NaN {int(F.isna().sum().sum())}", flush=True)
    embeddings()
    print(f"prepare done in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- pre-registration
def model_sets():
    sets = {}
    for s, f in (("v1", "final_preregistration.json"), ("v2", "final_v2_preregistration.json")):
        pre = json.load(open(OUT / "results" / f))
        sets[s] = {"source": f"code/rerun/outputs/results/{f}",
                   "models": {k: v["members"] for k, v in pre["models"].items()},
                   "baselines": [FROZEN, A1]}
    return sets


def prereg_dict():
    return {
        "written": "2026-10-29, before any external evaluation",
        "cohort": "Facial Skin (Roboflow ycphacks24bullets v2, MIT) after s17 dedup: 636 photos; test-only, never "
                  "used for training, tuning or model choice",
        "preprocessing": "photo stretched to 640x640 (as our Roboflow export); YOLO boxes; inputs rebuilt with "
                         "s01/s09/s10/s11 code; frozen embeddings in fp32 on CPU",
        "label_map": LABEL_MAP["map"], "sensitivity_only": LABEL_MAP["sensitivity_only"],
        "excluded_classes": sorted(LABEL_MAP["excluded"]),
        "subsets": SUBSETS,
        "metrics": "accuracy; macro-F1 over the classes present in the subset; per-class F1; 5-seed mean and "
                   "5-seed probability ensemble; photo-clustered bootstrap 95% CI (2000) of the seed-mean macro-F1",
        "model_sets": model_sets(),
        "baselines": "frozen MobileNetV2 + GWO-PSO head (s04 Full) and CNN-only head (A1), retrained with SEEDS on "
                     "the set's training split (folds != 0)",
        "not_evaluated": "Paper model + T1-T5: its fine-tuned weights were never saved (s06 / s22 keep predictions)",
        "rule": "each model set is evaluated once; evaluate refuses to overwrite its results file",
    }


def prereg():
    assert not PREREG_FILE.exists(), "pre-registration already written"
    json.dump(prereg_dict(), open(PREREG_FILE, "w"), indent=2)
    print("written", PREREG_FILE)


# ---------------------------------------------------------------- evaluation
def photo_ctx(ext):
    """s10 photoctx features over the ROIs that are tokens of each photo."""
    out = pd.DataFrame(index=ext.index, columns=["ctx_n_rois", "ctx_size_rank", "ctx_logarea_rel"], dtype=float)
    for _, g in ext.groupby("image_path", sort=False):
        areas = ((g.x2 - g.x1 + 1) * (g.y2 - g.y1 + 1)).values
        out.loc[g.index, "ctx_n_rois"] = len(g)
        out.loc[g.index, "ctx_size_rank"] = [(areas < a).mean() for a in areas]
        out.loc[g.index, "ctx_logarea_rel"] = np.log(areas / np.median(areas))
    return out


def ours(split):
    import trainutil as T
    df = apply_split(pd.read_csv(OUT / "features.csv"), split)
    return df, (lambda seed: T.dev_split(df, "final", 0, seed)[0])


def member_dir(name):
    from ckpt import CKPT
    hits = sorted((CKPT / "final").glob(f"{name}__*"))
    assert len(hits) == 1, f"expected one final folder for {name}, found {hits}"
    return hits[0]


@torch.no_grad()
def predict_ctx(name, ext, F, emb):
    """s13 member: tokens = [frozen embeddings + tabular], one set per photo. -> (seeds, N, C)"""
    import s13_context as S13
    cfg = {**S13.DEFAULT, **S13.CONFIGS[name]}
    df, train_rows = ours(cfg.get("split", "v1"))
    X, _ = S13.features(cfg, df)
    bbs = cfg["backbone"] if isinstance(cfg["backbone"], list) else [cfg["backbone"]]
    groups = json.load(open(OUT / "features_v2_groups.json"))
    tab = cfg["tabular"] + (["photoctx"] if cfg["photo_stats"] and cfg["context"] else [])
    Fx = pd.concat([F.loc[ext.index].reset_index(drop=True), photo_ctx(ext).reset_index(drop=True)], axis=1)
    Xe = np.hstack([emb[f"{b}__{i}"][ext.index] for b in bbs for i in cfg["images"]]
                   + [Fx[[c for t in tab for c in groups[t]]].values]).astype(np.float32)
    assert Xe.shape[1] == X.shape[1]
    photos = [np.flatnonzero((ext.image_path == p).values) for p in ext.image_path.unique()]
    out = []
    for seed in SEEDS:
        sc = StandardScaler().fit(X[train_rows(seed)])
        Z = torch.tensor(np.nan_to_num(sc.transform(Xe)), dtype=torch.float32)
        model = S13.SetNet(cfg, X.shape[1], 0)
        model.load_state_dict(torch.load(member_dir(name) / "final_0" / f"seed_{seed}" / "best.pt",
                                         map_location="cpu", weights_only=False)["model"])
        model.eval()
        P = np.zeros((len(ext), len(CLASSES)), np.float32)
        for ix in photos:
            x = Z[ix][None]
            P[ix] = model(x, torch.zeros(1, len(ix), dtype=torch.bool))[0].softmax(1).numpy()
        out.append(P)
    return np.stack(out)


@torch.no_grad()
def predict_ft(name, ext, F, crops=None):
    """s12 member: fine-tuned CNN on tight13 (+ ctx25) crops + tabular features, flip TTA. -> (seeds, N, C)"""
    import timm
    import s12_configs
    import s12_train as S12
    cfg = {**S12.DEFAULT, **s12_configs.CONFIGS[name]}
    assert not cfg["extra"] and cfg["res"] == S
    df, train_rows = ours(cfg.get("split", "v1"))
    crops = crops or {k: np.load(XO / f"crops_{k}.npy", mmap_mode="r") for k in ("tight13", "ctx25")}
    assert cfg["rgb"] == "tight13" and cfg["rgb2"] in (None, "ctx25")
    out = []
    for seed in SEEDS:
        tr = train_rows(seed)
        _, cols = S12.hc_matrix(cfg, df, tr)
        H = None
        if cols:
            ours_h = pd.read_csv(OUT / cfg["hc_file"])[cols].values.astype(np.float32)
            sc = StandardScaler().fit(ours_h[tr])
            src = F if cfg["hc_file"] == "features_v2.csv" else pd.read_csv(XO / "rois.csv")
            H = torch.tensor(np.nan_to_num(sc.transform(src.loc[ext.index, cols].values.astype(np.float32))),
                             dtype=torch.float32)
        model = S12.Net(cfg, 0 if H is None else H.shape[1])
        model.load_state_dict(torch.load(member_dir(name) / "final_0" / f"seed_{seed}" / "best.pt",
                                         map_location="cpu", weights_only=False)["model"])
        model.eval()
        dc = timm.data.resolve_data_config({}, model=model.backbone)
        mean, std = (torch.tensor(dc[k]).view(1, 3, 1, 1) for k in ("mean", "std"))
        prep = lambda a, ix: (torch.from_numpy(np.ascontiguousarray(a[ix])).permute(0, 3, 1, 2).float() / 255 - mean) / std
        idx = ext.index.values
        P = []
        for s in range(0, len(idx), 64):
            ix, b = idx[s:s + 64], slice(s, s + 64)
            x = prep(crops[cfg["rgb"]], ix)
            x2 = prep(crops["ctx25"], ix) if cfg["rgb2"] else None
            h = None if H is None else H[b]
            p = model(x, h, x2).softmax(1)
            if cfg["tta"]:
                p = (p + model(x.flip(3), h, None if x2 is None else x2.flip(3)).softmax(1)) / 2
            P.append(p.numpy())
        out.append(np.concatenate(P))
    return np.stack(out)


def predict_frozen(kind, split, ext, H, emb):
    """s04 heads (frozen MobileNetV2 tight-crop embedding [+ GWO-PSO features]), retrained per seed. -> (seeds, N)"""
    from s04_models import train_predict
    df = apply_split(pd.read_csv(OUT / "features.csv"), split)
    tr = (df.fold != 0).values
    E = np.load(EMB / "mobilenetv2.npy")
    Xtr, Xe = [E[tr]], [emb["mobilenetv2__tight"][ext.index]]
    if kind == "fusion":
        sel = json.load(open(OUT / "feature_selection" / "hybrid_bal_wf1.json"))["selected"]
        sc = StandardScaler().fit(df.loc[tr, sel])
        Xtr.append(sc.transform(df.loc[tr, sel]))
        Xe.append(sc.transform(H.loc[ext.index, sel]))
    Xtr, Xe = np.hstack(Xtr), np.hstack(Xe)
    return np.stack([train_predict(kind, Xtr, df["class"].values[tr], [Xe], seed)[0] for seed in SEEDS])


def f1s(y, p, labels):
    """Per-class F1 over `labels` (fast, for the bootstrap)."""
    tp = np.array([np.sum((y == c) & (p == c)) for c in labels], float)
    fp = np.array([np.sum((y != c) & (p == c)) for c in labels], float)
    fn = np.array([np.sum((y == c) & (p != c)) for c in labels], float)
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)


def score(y, P, groups, probs=None, n_boot=2000):
    """P: (seeds, N) labels. Seed-mean metrics, photo-clustered bootstrap CI of the seed-mean macro-F1."""
    labels = sorted(set(y))
    per = np.array([f1s(y, p, labels) for p in P])
    rec = {"n_rois": len(y), "n_photos": len(set(groups)), "acc": np.mean([(p == y).mean() for p in P]),
           "mF1": per.mean(1).mean(), "mF1_sd": per.mean(1).std(ddof=1)}
    rng = np.random.RandomState(0)
    ug = np.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in ug}
    boots = []
    for _ in range(n_boot):
        ix = np.concatenate([by_g[g] for g in rng.choice(ug, len(ug))])
        boots.append(np.mean([f1s(y[ix], p[ix], labels).mean() for p in P]))
    rec["ci95_low"], rec["ci95_high"] = np.percentile(boots, [2.5, 97.5])
    if probs is not None:
        e = probs.mean(0).argmax(1)
        rec["ens_acc"], rec["ens_mF1"] = (e == y).mean(), f1s(y, e, labels).mean()
    for c, f in zip(labels, per.mean(0)):
        rec[f"f1_{CLASSES[c]}"] = f
    for c in range(len(CLASSES)):
        rec[f"n_{CLASSES[c]}"] = int((y == c).sum())
    return rec


def ext_sets(rois):
    base = rois[~rois.whitehead_variant]                         # tokens/ROIs for main, acne04, all
    wh = rois[rois.subset == "main"]                             # main + whiteheads (as acne)
    sel_rows = {"main": base.subset == "main", "acne04": base.subset == "acne04", "all": base.subset.notna()}
    return base, wh, sel_rows


def subset_view(subset, preds, sel_rows):
    """-> (ext, P, probs, mask) of one reported subset from preds = {"base"|"wh": (ext, P, probs)}."""
    ext, P, probs = preds["wh" if subset == "main+whiteheads" else "base"]
    m = np.ones(len(ext), bool) if subset == "main+whiteheads" else sel_rows[subset].values
    return ext, P, probs, m


def predict_set(label, models, split, rois, F, emb):
    """All ROI predictions of one model -> {"base"|"wh": (ext rows, labels (seeds, N), probs or None)}."""
    base, wh, _ = ext_sets(rois)
    if label in (FROZEN, A1):  # per-ROI model: predict every ROI once, then slice
        P_all = predict_frozen("fusion" if label == FROZEN else "cnn", split, rois, rois, emb)
        return {k: (ext, P_all[:, ext.index], None) for k, ext in (("base", base), ("wh", wh))}
    per_set, preds = {"base": [], "wh": []}, {}
    for member in models[label]:
        kind, name = member.split(":")
        if kind == "ctx":  # the context arm sees the other ROIs of the photo, so each ROI set is separate
            for k, ext in (("base", base), ("wh", wh)):
                per_set[k].append(predict_ctx(name, ext, F, emb))
        else:
            p_all = predict_ft(name, rois, F)
            for k, ext in (("base", base), ("wh", wh)):
                per_set[k].append(p_all[:, ext.index])
    for k, ext in (("base", base), ("wh", wh)):
        probs = np.mean(per_set[k], 0)
        preds[k] = (ext, probs.argmax(2), probs)
    return preds


def load_inputs():
    rois = pd.read_csv(XO / "rois.csv")
    F = pd.read_csv(XO / "features_v2.csv")
    emb = {f"{n}__{i}": np.load(XO / "emb" / f"{n}__{i}.npy") for n, ins in EMBEDS.items() for i in ins}
    return rois, F, emb


def evaluate(which):
    assert PREREG_FILE.exists(), "run `python s23_external.py prereg` first"
    pre = json.load(open(PREREG_FILE))
    assert pre["model_sets"][which] == model_sets()[which], "final pre-registration changed since external prereg"
    out_f = XR / f"external_{which}_models.csv"
    assert not out_f.exists(), f"{out_f.name} exists: each model set is evaluated once"
    rois, F, emb = load_inputs()
    _, _, sel_rows = ext_sets(rois)
    results, saved, all_preds = [], {}, {}
    models = dict(pre["model_sets"][which]["models"])
    for label in [FROZEN, A1] + list(models):
        t0 = time.time()
        preds = all_preds[label] = predict_set(label, models, which, rois, F, emb)
        for k, (ext, P, probs) in preds.items():  # per-ROI predictions (rows of rois.csv) for later error analysis
            saved[f"{label}|{k}|rows"], saved[f"{label}|{k}|pred"] = ext.index.values, P
            if probs is not None:
                saved[f"{label}|{k}|probs"] = probs
        for subset in SUBSETS:
            ext, P, probs, m = subset_view(subset, preds, sel_rows)
            y = ext["class"].values[m]
            results.append({"set": which, "model": label, "subset": subset,
                            **score(y, P[:, m], ext.group.values[m], None if probs is None else probs[:, m])})
        print(f"  {label}: {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(results).round(4)
    res.to_csv(out_f, index=False)
    np.savez_compressed(XR / f"external_{which}_preds.npz", **saved)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 45):
        cols = ["model", "subset", "n_rois", "acc", "mF1", "ci95_low", "ci95_high", "ens_acc", "ens_mF1"]
        print(res[cols + [c for c in res.columns if c.startswith("f1_")]].to_string(index=False))
    extra_scores(which, all_preds, sel_rows)


# ---------------------------------------------------------------- extra scores (added after v1 was evaluated)
# acne / blackhead / darkspot / nodules are one "acne family"; freckle and skin redness stay separate.
COARSE = {"acne family": ["acne", "blackhead", "darkspot", "nodules"], "freckle": ["freckle"],
          "skin redness": ["skinredness"]}
TO_COARSE = np.array([next(i for i, v in enumerate(COARSE.values()) if c in v) for c in CLASSES])
AGREE_FILE = OUT / "diagnose" / "label_agreement" / "pairs.csv"
AGREE_MIN = 0.8


def label_agreement():
    """s24: per our class, share of paired boxes (same photo, IoU >= 0.3) the external set gives the same mapped class."""
    P = pd.read_csv(AGREE_FILE)
    m = P[(P.ext_class != "(none)") & (P.our_class != "(none)")]
    same = m.ext_class.map(LABEL_MAP["map"]).eq(m.our_class)
    return pd.DataFrame({"n_pairs": m.groupby("our_class").size(), "agreement": same.groupby(m.our_class).mean()}
                        ).reindex(CLASSES)


def agreed_classes():
    a = label_agreement().agreement
    return [CLASSES.index(c) for c in CLASSES if a[c] >= AGREE_MIN]


def prf(y, p, labels):
    tp = np.array([np.sum((y == c) & (p == c)) for c in labels], float)
    npred = np.array([np.sum(p == c) for c in labels], float)
    ntrue = np.array([np.sum(y == c) for c in labels], float)
    d = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    return d(tp, npred), d(tp, ntrue), d(2 * tp, npred + ntrue)


def boot_ci(y, P, groups, fn, n_boot=2000):
    """Photo-clustered bootstrap 95% CI of the seed mean of fn(y, p) (same resampling as score)."""
    rng = np.random.RandomState(0)
    ug = np.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in ug}
    boots = []
    for _ in range(n_boot):
        ix = np.concatenate([by_g[g] for g in rng.choice(ug, len(ug))])
        boots.append(np.mean([fn(y[ix], p[ix]) for p in P]))
    return np.percentile(boots, [2.5, 97.5])


def extra_scores(which, all_preds, sel_rows):
    """-> external_<set>_classes.csv (per-class P/R/F1, fine and coarse) and external_<set>_extra.csv
    (coarse 3-group and agreement-restricted macro-F1). Seed means; ens_ = 5-seed probability ensemble."""
    agree = agreed_classes()
    cls_rows, ext_rows = [], []
    for label, preds in all_preds.items():
        for subset in SUBSETS:
            ext, P, probs, m = subset_view(subset, preds, sel_rows)
            y, P, g = ext["class"].values[m], P[:, m], ext.group.values[m]
            yc, Pc = TO_COARSE[y], TO_COARSE[P]
            fine, coarse = sorted(set(y)), sorted(set(yc))
            agr = [c for c in fine if c in agree]
            ens = None if probs is None else probs[:, m].mean(0).argmax(1)
            for level, yy, PP, labs, names in (("fine", y, P, fine, CLASSES), ("coarse", yc, Pc, coarse, list(COARSE))):
                stats = np.array([prf(yy, p, labs) for p in PP]).mean(0)  # (3, labels)
                ens_st = None if ens is None else prf(yy, ens if level == "fine" else TO_COARSE[ens], labs)
                for j, c in enumerate(labs):
                    cls_rows.append({"set": which, "model": label, "subset": subset, "level": level,
                                     "class": names[c], "n": int((yy == c).sum()), "precision": stats[0, j],
                                     "recall": stats[1, j], "f1": stats[2, j],
                                     **({} if ens_st is None else {"ens_precision": ens_st[0][j],
                                                                   "ens_recall": ens_st[1][j], "ens_f1": ens_st[2][j]})})
            f_c = lambda yy, p: f1s(yy, p, coarse).mean()
            f_a = lambda yy, p: f1s(yy, p, agr).mean()
            rec = {"set": which, "model": label, "subset": subset, "n_rois": len(y),
                   "agree_classes": "+".join(CLASSES[c] for c in agr),
                   "coarse_acc": np.mean([(p == yc).mean() for p in Pc]), "coarse_mF1": np.mean([f_c(yc, p) for p in Pc])}
            rec["coarse_ci95_low"], rec["coarse_ci95_high"] = boot_ci(yc, Pc, g, f_c)
            if agr:
                rec["agree_mF1"] = np.mean([f_a(y, p) for p in P])
                rec["agree_ci95_low"], rec["agree_ci95_high"] = boot_ci(y, P, g, f_a)
            if ens is not None:
                rec["ens_coarse_acc"], rec["ens_coarse_mF1"] = (TO_COARSE[ens] == yc).mean(), f_c(yc, TO_COARSE[ens])
                if agr:
                    rec["ens_agree_mF1"] = f_a(y, ens)
            ext_rows.append(rec)
    pd.DataFrame(cls_rows).round(4).to_csv(XR / f"external_{which}_classes.csv", index=False)
    ex = pd.DataFrame(ext_rows).round(4)
    ex.to_csv(XR / f"external_{which}_extra.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 45):
        print(ex.to_string(index=False))


def rescore(which):
    """Extra scores of an already evaluated set from its saved predictions. v1 was evaluated before predictions
    were saved: its predictions are regenerated (CPU) once, checked against external_v1_models.csv, and saved."""
    res_f, npz_f = XR / f"external_{which}_models.csv", XR / f"external_{which}_preds.npz"
    assert res_f.exists(), f"{res_f.name} missing: run the pre-registered `evaluate {which}` first"
    if not npz_f.exists() and (XR / f"external_{which}_preds_rerun.npz").exists():
        npz_f = XR / f"external_{which}_preds_rerun.npz"
    rois = pd.read_csv(XO / "rois.csv")
    base, wh, sel_rows = ext_sets(rois)
    res = pd.read_csv(res_f)
    labels = list(dict.fromkeys(res.model))
    all_preds = {}
    if npz_f.exists():
        z = np.load(npz_f)
        for label in labels:
            all_preds[label] = {}
            for k, ext in (("base", base), ("wh", wh)):
                assert (z[f"{label}|{k}|rows"] == ext.index.values).all()
                pk = f"{label}|{k}|probs"
                all_preds[label][k] = (ext, z[f"{label}|{k}|pred"], z[pk] if pk in z.files else None)
    else:
        assert which == "v1", "only v1 predates saved predictions"
        assert not torch.cuda.is_available(), "regenerate on CPU: set CUDA_VISIBLE_DEVICES=''"
        _, F, emb = load_inputs()
        models = dict(json.load(open(PREREG_FILE))["model_sets"][which]["models"])
        saved = {}
        for label in labels:
            t0 = time.time()
            preds = all_preds[label] = predict_set(label, models, which, rois, F, emb)
            for k, (ext, P, probs) in preds.items():
                saved[f"{label}|{k}|rows"], saved[f"{label}|{k}|pred"] = ext.index.values, P
                if probs is not None:
                    saved[f"{label}|{k}|probs"] = probs
            for subset in SUBSETS:  # reproduction check against the pre-registered run (seed-mean macro-F1)
                ext, P, _, m = subset_view(subset, preds, sel_rows)
                y = ext["class"].values[m]
                mf1 = np.mean([f1s(y, p, sorted(set(y))).mean() for p in P[:, m]])
                ref = res[(res.model == label) & (res.subset == subset)].mF1.item()
                print(f"  reproduce {label[:40]:40s} {subset:16s} mF1 {mf1:.4f} vs {ref:.4f} (d {mf1 - ref:+.4f})")
            print(f"  {label}: {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(XR / f"external_{which}_preds_rerun.npz", **saved)  # regenerated, not the original run
    extra_scores(which, all_preds, sel_rows)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("evaluate", "rescore"):
        {"evaluate": evaluate, "rescore": rescore}[cmd](sys.argv[2])
    else:
        {"prepare": prepare, "prereg": prereg}[cmd]()
