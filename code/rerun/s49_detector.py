"""Step 49: class-agnostic lesion detector (YOLOv8) for the demo app (app/streamlit_app.py).

The classifiers were trained on hand-drawn boxes; a new photo has none, so the app needs a detector.
Leak-safe: trained on split-v2 folds 1-3, early-stopped/validated on fold 4. Test fold 0 is NOT used for
training, validation or selection (the detector is a demo component, not a paper result).

  python s49_detector.py prepare   -> outputs/detector/{images,labels}/{train,val}/ + data.yaml (hard links)
  python s49_detector.py train     -> outputs/detector/run/weights/best.pt
  python s49_detector.py val       -> fold-4 recall/precision/mAP of the trained detector
"""
import os
import sys

import pandas as pd

from common import OUT, apply_split

DET = OUT / "detector"
TRAIN_FOLDS, VAL_FOLDS = (1, 2, 3), (4,)


def prepare():
    df = apply_split(pd.read_csv(OUT / "features.csv"), "v2")
    n = {"train": 0, "val": 0}
    for path, g in df.groupby("image_path"):
        f = int(g.fold.iloc[0])
        split = "train" if f in TRAIN_FOLDS else "val" if f in VAL_FOLDS else None
        if split is None:  # fold 0 = test: never used
            continue
        img_dir, lbl_dir = DET / "images" / split, DET / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        src = os.path.abspath(path)
        dst = img_dir / os.path.basename(src)
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                import shutil
                shutil.copy2(src, dst)
        W = H = 640  # every Roboflow image is 640x640 (stretched)
        lines = [f"0 {(r.x1 + r.x2) / 2 / W:.6f} {(r.y1 + r.y2) / 2 / H:.6f} {(r.x2 - r.x1) / W:.6f} "
                 f"{(r.y2 - r.y1) / H:.6f}" for r in g.itertuples()]
        (lbl_dir / (dst.stem + ".txt")).write_text("\n".join(lines) + "\n")
        n[split] += 1
    (DET / "data.yaml").write_text(f"path: {DET.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: lesion\n")
    print("images:", n)


RUNS = {640: ("run", 8), 1280: ("run1280", 4)}  # imgsz -> (run name, batch); 1280 upsamples for tiny lesions


def train(imgsz=640):
    from ultralytics import YOLO
    name, batch = RUNS[imgsz]
    m = YOLO("yolov8s.pt")
    m.train(data=str(DET / "data.yaml"), imgsz=imgsz, epochs=80, patience=15, batch=batch, workers=2,
            project=str(DET), name=name, exist_ok=True, seed=42, deterministic=False,
            degrees=10, fliplr=0.5, mosaic=1.0, close_mosaic=10, max_det=300, plots=True, verbose=True)


def val(imgsz=640):
    import json
    from ultralytics import YOLO
    name, batch = RUNS[imgsz]
    m = YOLO(str(DET / name / "weights" / "best.pt"))
    r = m.val(data=str(DET / "data.yaml"), imgsz=imgsz, batch=batch, conf=0.001, iou=0.6, max_det=300,
              project=str(DET), name=f"val_{name}", exist_ok=True)
    out = {"run": name, "imgsz": imgsz, "precision": float(r.box.mp), "recall": float(r.box.mr),
           "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)}
    print(out)
    json.dump(out, open(DET / f"val_{name}.json", "w"), indent=2)


if __name__ == "__main__":
    fn = {"prepare": prepare, "train": train, "val": val}[sys.argv[1]]
    fn(*[int(a) for a in sys.argv[2:]])
