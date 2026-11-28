"""Step 25: extra datasets as training sources for multi-source training (s12 config key `sources`).

Each source keeps its OWN label set: s24 showed that the datasets name the same lesions differently, so nothing is
forced onto our 6 classes. s12 trains one shared backbone with one classifier head per source; our test is scored
with our head only. Inputs are rebuilt with the same code as for our data (s23: photo stretched to 640, s09 SAM
masks, s10 crops / features), CPU only.

Facial Skin (decided 2026-10-29): ACNE04-sourced photos are test-only (possible same patients as our test set);
the other photos are split in half by duplicate cluster (StratifiedGroupKFold, seed 0): `train` feeds the Facial
Skin head, `test` is the held-out external test (scored with our head via external/cohort/label_map.json).

  python s25_sources.py facial_skin -> external/sources/facial_skin/{rois.csv, classes.json, features_v2.csv,
                                       crops_{tight,tight13,ctx25}.npy, masks_meta.csv}
  python s25_sources.py barely_mirror | tan_nhang | eastwest_acne   (after s26_dedup_source.py <name>)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

import s23_external as X
from common import CLASSES, ROOT
from s01_extract import read_boxes

SOURCES = ROOT / "external" / "sources"
MIN_TRAIN_BOXES = 20  # rarer source classes get no logit in the source head (rows kept for testing only)

# raw source class -> source head class (None = not a lesion, dropped)
FACIAL_SKIN = {"3": "pigment patch", "acne scar": "acne scar", "blackhead": "blackheads", "blackheads": "blackheads",
               "dark spot": "dark spot", "darkspot": "dark spot", "freckle": "freckle", "nodules": "nodules",
               "papules": "papules", "pustules": "pustules", "skinredness": "skinredness", "vascular": "vascular",
               "whitehead": "whiteheads", "whiteheads": "whiteheads", "melasma": "pigment patch",
               "Dark Circle": None, "Dark circle": None, "Eyebag": None, "wrinkle": None}


def facial_skin_rois():
    names = yaml.safe_load(open(X.SRC / "data.yaml"))["names"]
    rep = pd.read_csv(ROOT / "external" / "cohort" / "dedup_report.csv")
    rep = rep[(rep.dataset == "facial_skin_ycphacks") & rep.keep.astype(str).eq("True")]
    meta = {Path(f).name: (c, str(a) == "True") for f, c, a in zip(rep.file, rep.ext_cluster, rep.acne04_source)}
    lmap = {**X.LABEL_MAP["map"], **X.LABEL_MAP["sensitivity_only"]}
    rows = []
    for p in sorted((X.SRC / "images").iterdir()):
        cluster, acne04 = meta[p.name]
        for c, x1, y1, x2, y2 in read_boxes(p, X.SIDE, X.SIDE):
            src = names[c]
            if FACIAL_SKIN[src] is None:
                continue
            ours = lmap.get(src)
            rows.append({"image_path": str(p), "group": p.name, "cluster": f"fs{cluster}", "x1": x1, "y1": y1,
                         "x2": x2, "y2": y2, "roi_w": x2 - x1, "roi_h": y2 - y1, "raw_class": src,
                         "source_class": FACIAL_SKIN[src], "subset": "acne04" if acne04 else "main",
                         "our_class": CLASSES.index(ours) if ours else -1,
                         "whitehead_variant": src in X.LABEL_MAP["sensitivity_only"]})
    df = pd.DataFrame(rows)
    df["role"] = "test_acne04"
    main = df.subset == "main"
    sgk = StratifiedGroupKFold(2, shuffle=True, random_state=0)
    tr_i, _ = next(sgk.split(np.zeros(main.sum()), df.source_class[main], df.cluster[main]))
    train_clusters = set(df.cluster[main].iloc[tr_i])
    df.loc[main, "role"] = np.where(df.cluster[main].isin(train_clusters), "train", "test")
    return df


# downloaded Roboflow sources (s26 dedup first): raw class -> head class; anything not listed is lower-cased
RENAME = {"barely_mirror": {"hyperpigmentation - scars": "hyperpigmentation-scars", "nodules - cysts": "nodules-cysts"},
          "tan_nhang": {"Freckles": "freckle", "freckles": "freckle", "nam_tan_nhang": "melasma-freckle"},
          "eastwest_acne": {"whitehead": "whiteheads", "Whitehead": "whiteheads", "blackhead": "blackheads"}}


def roboflow_rois(name):
    """Kept photos of a downloaded source (s26 dedup.csv); every ROI trains the source head."""
    from s26_dedup_source import RAW
    names = yaml.safe_load(open(RAW[name] / "data.yaml"))["names"]
    d = pd.read_csv(SOURCES / name / "dedup.csv")
    d = d[d.keep]
    rows = []
    for f, cl in zip(d.file, d.cluster):
        for c, x1, y1, x2, y2 in read_boxes(Path(f), X.SIDE, X.SIDE):
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            rows.append({"image_path": f, "group": Path(f).name, "cluster": f"{name}{cl}", "x1": x1, "y1": y1,
                         "x2": x2, "y2": y2, "roi_w": x2 - x1, "roi_h": y2 - y1, "raw_class": names[c],
                         "source_class": RENAME[name].get(names[c], names[c].lower()), "subset": "train",
                         "our_class": -1, "whitehead_variant": False, "role": "train"})
    return pd.DataFrame(rows)


def finish(name, df):
    """Head classes, SAM masks, crops and features for every ROI of a source -> SOURCES/name."""
    out = SOURCES / name
    out.mkdir(parents=True, exist_ok=True)
    counts = df[df.role == "train"].source_class.value_counts()
    classes = sorted(counts[counts >= MIN_TRAIN_BOXES].index)
    df["class"] = df.source_class.map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)
    df = df.reset_index(drop=True)
    assert not set(df.cluster[df.role == "train"]) & set(df.cluster[df.role != "train"]), "cluster on both sides"
    json.dump({"classes": classes, "train_counts": {c: int(counts[c]) for c in classes},
               "dropped_rare": {c: int(n) for c, n in counts.items() if c not in classes}},
              open(out / "classes.json", "w"), indent=2)
    print(pd.crosstab(df.source_class, df.role), flush=True)
    t0 = time.time()
    X.XO = out  # s23 writes its crop memmaps under XO
    masks, mmeta = X.sam_masks(df)
    mmeta.to_csv(out / "masks_meta.csv")
    print(f"SAM done {time.time() - t0:.0f}s, fallback {mmeta.fallback.mean():.1%}", flush=True)
    H, F = X.crops_and_features(df, masks, mmeta)
    pd.concat([df, H], axis=1).to_csv(out / "rois.csv", index=False)
    F.to_csv(out / "features_v2.csv", index=False)
    print(f"{name}: {len(df)} ROIs, {df.group.nunique()} photos, done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    finish(name, facial_skin_rois() if name == "facial_skin" else roboflow_rois(name))
