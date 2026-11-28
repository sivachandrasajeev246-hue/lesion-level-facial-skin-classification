"""Inference pipeline for the demo app: photo -> detected lesions -> Plan A context-ensemble labels + explanations.

Reuses the exact feature code of the training pipeline (code/rerun: s01 handcrafted, s09 SAM masks, s10 tabular
features and crops, s11 frozen embeddings, s13 SetNet), so a new photo is processed like a training photo.
Classifier = the pre-registered Plan A context ensemble (s22): 3 members x 5 seeds, probabilities averaged.
"""
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "code" / "rerun"
sys.path.insert(0, str(RERUN))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import s13_context as S13  # noqa: E402
import trainutil as T  # noqa: E402
from common import CLASSES, EMB, OUT, SEEDS, apply_split  # noqa: E402
from s01_extract import handcrafted  # noqa: E402
from s09_masks import FILL_MIN, INSIDE_MIN, IOU_MIN, window  # noqa: E402
from s10_inputs import colour_stats, indices, mask_in, shades_of_gray, win13, win25  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 640  # every training photo is a 640x640 (stretched) Roboflow export
MEMBERS = ["v2_ctx_set_s_sog", "v2_ctx_set_cnx", "v2_ctx_set_s_l3"]
BB = {"convnext_tiny": "convnext_tiny.fb_in1k", "dinov2_s": "vit_small_patch14_dinov2.lvd142m"}
def pick_detector():
    """Rule fixed before the 1280 run finished: use the detector with the higher CV fold-4 mAP50 (never test fold 0)."""
    det = OUT / "detector"
    best = ("run", 640, -1.0)
    for name, imgsz in (("run", 640), ("run1280", 1280)):
        w, v = det / name / "weights" / "best.pt", det / f"val_{name}.json"
        if w.exists() and v.exists():
            score = json.load(open(v))["mAP50"]
            if score > best[2]:
                best = (name, imgsz, score)
    return det / best[0] / "weights" / "best.pt", best[1]


DETECTOR, DET_IMGSZ = pick_detector()
CACHE = Path(__file__).resolve().parent / "cache"
COLORS = {"acne": (0, 200, 0), "blackhead": (0, 255, 255), "darkspot": (255, 0, 0), "freckle": (255, 215, 0),
          "nodules": (30, 144, 255), "skinredness": (255, 0, 255)}  # RGB; darkspot = red


class Rows:
    """Minimal attribute view used by the s09/s10 window helpers."""

    def __init__(self, x1, y1, x2, y2):
        self.x1, self.y1, self.x2, self.y2 = x1, y1, x2, y2


# --------------------------------------------------------------------------- loading
class Pipeline:
    def __init__(self):
        self.groups = json.load(open(OUT / "features_v2_groups.json"))
        self.F2 = pd.read_csv(OUT / "features_v2.csv")
        self.medians = self.F2.median(numeric_only=True)
        self.members = {}
        for m in MEMBERS:
            d = Path(glob.glob(str(RERUN / "Checkpoints" / "final" / f"{m}__*" / "final_0"))[0])
            cfg = {**S13.DEFAULT, **json.load(open(d / "seed_42" / "config.json"))["config"]}
            self.members[m] = {"cfg": cfg, "dir": d}
        self._scalers()
        self.nets = {}
        for m, info in self.members.items():
            for s in SEEDS:
                d_in = len(info["scaler"][s][0])
                net = S13.SetNet(info["cfg"], d_in, 0).to(DEV).eval()
                net.load_state_dict(torch.load(info["dir"] / f"seed_{s}" / "best.pt", map_location=DEV,
                                               weights_only=False)["model"])
                self.nets[(m, s)] = net
        self.backbones, self.det, self.sam = {}, None, None

    def _scalers(self):
        """StandardScaler (mean, scale) per member and seed, fitted on that run's training rows (as s13.run_one)."""
        CACHE.mkdir(exist_ok=True)
        f = CACHE / "scalers.npz"
        if f.exists():
            z = np.load(f)
            for m, info in self.members.items():
                info["scaler"] = {s: (z[f"{m}_{s}_mean"], z[f"{m}_{s}_scale"]) for s in SEEDS}
            return
        from sklearn.preprocessing import StandardScaler
        df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
        out = {}
        for m, info in self.members.items():
            X, _ = S13.features(info["cfg"], df)
            info["scaler"] = {}
            for s in SEEDS:
                tr, _, _ = T.dev_split(df, "final", 0, s)
                sc = StandardScaler().fit(X[tr])
                info["scaler"][s] = (sc.mean_.astype(np.float32), sc.scale_.astype(np.float32))
                out[f"{m}_{s}_mean"], out[f"{m}_{s}_scale"] = info["scaler"][s]
        np.savez(f, **out)

    def backbone(self, name):
        if name not in self.backbones:
            import timm
            kw = {"img_size": 224} if "dinov2" in name else {}
            mdl = timm.create_model(BB[name], pretrained=True, num_classes=0, **kw).eval().to(DEV)
            cfg = timm.data.resolve_data_config({}, model=mdl)
            mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
            std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
            self.backbones[name] = (mdl, mean, std)
        return self.backbones[name]

    def detector(self):
        if self.det is None:
            from ultralytics import YOLO
            self.det = YOLO(str(DETECTOR))
        return self.det

    def sam_model(self):
        if self.sam is None:
            from transformers import SamModel, SamProcessor
            proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
            mdl = SamModel.from_pretrained("facebook/sam-vit-base").to(DEV)
            mdl = (mdl.half() if DEV == "cuda" else mdl).eval()
            self.sam = (proc, mdl)
        return self.sam

    # ----------------------------------------------------------------------- steps
    @staticmethod
    def prepare(img_rgb):
        """Resize like the training data (640x640 stretch). Returns the resized image and the scale back."""
        h, w = img_rgb.shape[:2]
        return cv2.resize(img_rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA), (w / SIZE, h / SIZE)

    def detect(self, img, conf=0.25, iou=0.5):
        r = self.detector().predict(img[..., ::-1], imgsz=DET_IMGSZ, conf=conf, iou=iou, max_det=300,
                                    verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            b = (max(0, int(x1)), max(0, int(y1)), min(SIZE - 1, int(x2)), min(SIZE - 1, int(y2)))
            if b[2] > b[0] and b[3] > b[1]:
                out.append((*b, float(c)))
        return out

    @torch.no_grad()
    def masks(self, img, boxes):
        """s09: SAM box-prompted masks with the same quality fallback (inscribed ellipse)."""
        proc, mdl = self.sam_model()
        h, w = img.shape[:2]
        inp = proc(img, return_tensors="pt")
        dt = torch.float16 if DEV == "cuda" else torch.float32
        emb = mdl.get_image_embeddings(inp["pixel_values"].to(DEV).to(dt))
        scale = 1024 / max(h, w)
        entries, meta = [], []
        for start in range(0, len(boxes), 32):
            chunk = boxes[start:start + 32]
            bt = torch.tensor([b[:4] for b in chunk], dtype=torch.float32)[None] * scale
            out = mdl(image_embeddings=emb, input_boxes=bt.to(DEV).to(dt), multimask_output=False)
            pm = proc.image_processor.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"],
                                                         inp["reshaped_input_sizes"])[0][:, 0].numpy()
            ious = out.iou_scores.float().cpu().numpy()[0, :, 0]
            for b, m, iou in zip(chunk, pm, ious):
                r = Rows(*b[:4])
                box = np.zeros_like(m)
                box[r.y1:r.y2 + 1, r.x1:r.x2 + 1] = True
                area, inside = m.sum(), (m & box).sum()
                fill, frac_in = inside / box.sum(), inside / max(area, 1)
                fb = iou < IOU_MIN or fill < FILL_MIN or frac_in < INSIDE_MIN
                if fb:
                    m = np.zeros_like(m, dtype=np.uint8)
                    cv2.ellipse(m, (((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2), (r.x2 - r.x1 + 1, r.y2 - r.y1 + 1), 0),
                                1, -1)
                    m = m.astype(bool)
                wx1, wy1, wx2, wy2 = window(r, h, w)
                entries.append((wx1, wy1, np.packbits(m[wy1:wy2, wx1:wx2], axis=None), (wy2 - wy1, wx2 - wx1)))
                meta.append({"fill": fill, "sam_iou": float(iou), "fallback": float(fb)})
        return entries, meta

    def tabular_and_crops(self, img, boxes, entries, meta):
        """s01 GWO features + s10 geom/shape/contrast/sog/photoctx, and the tight13 / ctx25 crops."""
        h, w = img.shape[:2]
        sog = shades_of_gray(img)
        areas = np.array([(b[2] - b[0] + 1) * (b[3] - b[1] + 1) for b in boxes])
        recs, t13, c25 = [], [], []
        rs = lambda a: cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR)
        for i, b in enumerate(boxes):
            r = Rows(*b[:4])
            hc = handcrafted(img[r.y1:r.y2 + 1, r.x1:r.x2 + 1])
            x1, y1, x2, y2 = win13(r, h, w)
            t13.append(rs(img[y1:y2, x1:x2]))
            wx = win25(r, h, w)
            c25.append(rs(img[wx[1]:wx[3], wx[0]:wx[2]]))
            rw = (max(0, r.x1 - (r.x2 - r.x1 + 1)), max(0, r.y1 - (r.y2 - r.y1 + 1)),
                  min(w, r.x2 + (r.x2 - r.x1 + 2)), min(h, r.y2 + (r.y2 - r.y1 + 2)))
            les = mask_in(entries[i], rw)
            ring = ~cv2.dilate(les.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            crop, scrop = img[rw[1]:rw[3], rw[0]:rw[2]], sog[rw[1]:rw[3], rw[0]:rw[2]]
            rec = {"box_w": r.x2 - r.x1 + 1, "box_h": r.y2 - r.y1 + 1,
                   "box_logarea": np.log((r.x2 - r.x1 + 1) * (r.y2 - r.y1 + 1)),
                   "box_aspect": (r.x2 - r.x1 + 1) / (r.y2 - r.y1 + 1),
                   "box_cx": (r.x1 + r.x2) / 2 / w, "box_cy": (r.y1 + r.y2) / 2 / h,
                   "ctx_n_rois": len(boxes), "ctx_size_rank": (areas < areas[i]).mean(),
                   "ctx_logarea_rel": np.log(areas[i] / np.median(areas)),
                   "shape_fill": meta[i]["fill"], "shape_sam_iou": meta[i]["sam_iou"],
                   "shape_fallback": meta[i]["fallback"]}
            from skimage.measure import regionprops
            props = regionprops(les.astype(np.uint8))
            if props:
                p = props[0]
                rec.update(shape_ecc=p.eccentricity, shape_solidity=p.solidity,
                           shape_compact=p.perimeter ** 2 / max(p.area, 1) / (4 * np.pi))
            for prefix, src in (("con", crop), ("sog", scrop)):
                st = colour_stats(src, les, ring)
                if st:
                    rec.update({f"{prefix}_{k}": v for k, v in st.items()})
            rec.update({c: hc[c] for c in self.groups["gwo"]})
            recs.append(rec)
        F = pd.DataFrame(recs).reindex(columns=self.F2.columns)
        F = F.fillna(self.medians)
        return F, {"tight13": np.stack(t13), "ctx25": np.stack(c25)}

    @torch.no_grad()
    def embed(self, crops):
        """s11: frozen pooled embeddings (bf16 autocast on GPU, as in training)."""
        out = {}
        for name in BB:
            mdl, mean, std = self.backbone(name)
            for inp, X in crops.items():
                x = torch.from_numpy(X).to(DEV).permute(0, 3, 1, 2).contiguous()
                x = (x.float() / 255 - mean) / std
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    f = mdl.forward_features(x)
                out[f"{name}__{inp}"] = mdl.forward_head(f.float(), pre_logits=True).float().cpu().numpy()
        return out

    def member_X(self, m, F, emb):
        cfg = self.members[m]["cfg"]
        bbs = cfg["backbone"] if isinstance(cfg["backbone"], list) else [cfg["backbone"]]
        parts = [emb[f"{b}__{i}"] for b in bbs for i in cfg["images"]]
        tab = cfg["tabular"] + (["photoctx"] if cfg["photo_stats"] and cfg["context"] else [])
        cols = [c for t in tab for c in self.groups[t]]
        parts.append(F[cols].values)
        return np.hstack(parts).astype(np.float32)

    def blocks(self, m):
        """Column ranges of each input block of member m (for feature occlusion)."""
        cfg = self.members[m]["cfg"]
        bbs = cfg["backbone"] if isinstance(cfg["backbone"], list) else [cfg["backbone"]]
        out, pos = {}, 0
        for b in bbs:
            for i in cfg["images"]:
                dim = 768 if b == "convnext_tiny" else 384
                key = "lesion crop (image)" if i == "tight13" else "surrounding skin (image)"
                out.setdefault(key, []).extend(range(pos, pos + dim))
                pos += dim
        names = {"gwo": "colour/texture (GWO-PSO)", "geom": "size & position", "shape": "shape (SAM mask)",
                 "contrast": "colour contrast vs skin", "sog": "colour contrast (normalised)",
                 "photoctx": "photo context stats"}
        tab = cfg["tabular"] + (["photoctx"] if cfg["photo_stats"] and cfg["context"] else [])
        for t in tab:
            out.setdefault(names[t], []).extend(range(pos, pos + len(self.groups[t])))
            pos += len(self.groups[t])
        return out

    # ----------------------------------------------------------------------- prediction
    @torch.no_grad()
    def probs(self, Xs, keep=None, occlude=None):
        """Ensemble probabilities (N, 6). keep: indices of lesions in the set; occlude: {member: (row, cols)}."""
        acc, n = 0, 0
        for (m, s), net in self.nets.items():
            mean, scale = self.members[m]["scaler"][s]
            X = np.nan_to_num((Xs[m] - mean) / scale)
            if occlude and m in occlude:
                row, cols = occlude[m]
                X = X.copy()
                X[row, cols] = 0.0  # = training mean
            if keep is not None:
                X = X[keep]
            x = torch.tensor(X, device=DEV)[None]
            pad = torch.zeros(1, len(X), dtype=torch.bool, device=DEV)
            acc = acc + net(x, pad).float().softmax(-1)[0].cpu().numpy()
            n += 1
        return acc / n

    def run(self, img_rgb, conf=0.25, boxes=None):
        img, back = self.prepare(img_rgb)
        if boxes is None:
            boxes = self.detect(img, conf)
        if not boxes:
            return {"img": img, "back": back, "boxes": [], "P": np.zeros((0, 6))}
        entries, meta = self.masks(img, boxes)
        F, crops = self.tabular_and_crops(img, boxes, entries, meta)
        emb = self.embed(crops)
        Xs = {m: self.member_X(m, F, emb) for m in MEMBERS}
        return {"img": img, "back": back, "boxes": boxes, "F": F, "crops": crops, "Xs": Xs,
                "P": self.probs(Xs)}

    # ----------------------------------------------------------------------- explanations
    def context_influence(self, res, i):
        """Leave-one-out: change in lesion i's predicted-class probability when lesion j is removed."""
        P, k = res["P"], int(res["P"][i].argmax())
        n = len(res["boxes"])
        out = []
        for j in range(n):
            if j == i:
                continue
            keep = [t for t in range(n) if t != j]
            p = self.probs(res["Xs"], keep=keep)[keep.index(i)]
            out.append((j, float(P[i, k] - p[k])))
        return sorted(out, key=lambda t: -abs(t[1]))

    def feature_contributions(self, res, i):
        """Occlusion: drop in lesion i's predicted-class probability when one input block is set to its training mean."""
        k = int(res["P"][i].argmax())
        base = res["P"][i, k]
        names = {}
        for m in MEMBERS:
            for name, cols in self.blocks(m).items():
                names.setdefault(name, {})[m] = cols
        out = {}
        for name, per_m in names.items():
            occ = {m: (i, cols) for m, cols in per_m.items()}
            out[name] = float(base - self.probs(res["Xs"], occlude=occ)[i, k])
        return dict(sorted(out.items(), key=lambda t: -t[1]))

    def gradcam(self, res, i):
        """Grad-CAM on the ConvNeXt-T member (5 seeds) for lesion i, for the lesion crop and the context crop."""
        m = "v2_ctx_set_cnx"
        k = int(res["P"][i].argmax())
        mdl, mean, std = self.backbone("convnext_tiny")
        cams = {}
        for inp in ("tight13", "ctx25"):
            x = torch.from_numpy(res["crops"][inp][i:i + 1]).to(DEV).permute(0, 3, 1, 2).contiguous()
            x = (x.float() / 255 - mean) / std
            cam_sum = 0
            for s in SEEDS:
                fmap = mdl.forward_features(x)
                fmap.retain_grad()
                pooled = mdl.forward_head(fmap, pre_logits=True)
                Xm = torch.tensor(res["Xs"][m], device=DEV)
                off = 0 if inp == "tight13" else 768
                Xm = torch.cat([Xm[:i], torch.cat([Xm[i:i + 1, :off], pooled, Xm[i:i + 1, off + 768:]], 1),
                                Xm[i + 1:]], 0)
                mu, sc = (torch.tensor(a, device=DEV) for a in self.members[m]["scaler"][s])
                Xn = torch.nan_to_num((Xm - mu) / sc)
                logit = self.nets[(m, s)](Xn[None], torch.zeros(1, len(Xn), dtype=torch.bool, device=DEV))[0, i, k]
                mdl.zero_grad()
                logit.backward()
                w = fmap.grad.mean((2, 3), keepdim=True)
                cam = torch.relu((w * fmap).sum(1))[0].detach()
                cam_sum = cam_sum + cam / (cam.max() + 1e-8)
            cam = (cam_sum / len(SEEDS)).cpu().numpy()
            cams[inp] = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        return cams


def draw(img, boxes, P, shape="box", highlight=None, min_prob=0.0, show=None, names=True, up=2):
    """Draw labelled circles / boxes (colour = predicted label) on an `up`x upscaled copy, so text stays readable."""
    out = cv2.resize(img, (img.shape[1] * up, img.shape[0] * up), interpolation=cv2.INTER_CUBIC)
    for n, (b, p) in enumerate(zip(boxes, P)):
        k = int(p.argmax())
        lab = CLASSES[k]
        if p[k] < min_prob or (show is not None and lab not in show):
            continue
        col = COLORS[lab]
        x1, y1, x2, y2 = (int(v * up) for v in b[:4])
        th = 4 if n == highlight else 2
        if shape == "circle":
            c = ((x1 + x2) // 2, (y1 + y2) // 2)
            rad = int(max(x2 - x1, y2 - y1) / 2 * 1.25) + 4
            cv2.circle(out, c, rad, col, th + 1, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1)
        text = f"{n} {lab}" if names else str(n)
        fs, ft = 0.8, 2  # large, bold label text
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        ty = y1 - 4 if y1 - tht - 6 >= 0 else y2 + tht + 4
        cv2.rectangle(out, (x1, ty - tht - 3), (x1 + tw + 4, ty + 3), col, -1)
        cv2.putText(out, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), ft, cv2.LINE_AA)
    return out
