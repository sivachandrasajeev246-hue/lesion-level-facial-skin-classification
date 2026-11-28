"""Shared paths, constants and helpers for the corrected (paper-faithful) pipeline."""
import os
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "MicronutrientDeficiencyData-1" / "MicronutrientDeficiencyData-1"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
EMB = OUT / "embeddings"
EMB.mkdir(exist_ok=True)

CLASSES = ["acne", "blackhead", "darkspot", "freckle", "nodules", "skinredness"]
NUM_CLASSES = len(CLASSES)
META = ["image_path", "split_rf", "group", "x1", "y1", "x2", "y2", "class", "roi_w", "roi_h", "ita", "fold"]
SEEDS = [42, 52, 62, 72, 82]
HOLDOUT_FOLD = 0  # StratifiedGroupKFold fold used as the 20% test set

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def source_group(filename):
    """Roboflow appends '.rf.<hash>' to every augmented copy; strip it to get the source photo."""
    return re.sub(r"\.rf\.[0-9a-f]+", "", filename)


def load_features():
    import pandas as pd
    df = pd.read_csv(OUT / "features.csv")
    feat_cols = [c for c in df.columns if c not in META]
    return df, feat_cols


def apply_split(df, version="v1"):
    """v1 = features.csv folds; v2 = duplicate-safe folds from s19 (outputs/split_v2.csv);
    v2r<t> = s48 rotation: split v2 with fold t relabelled 0 (the outer test fold of turn t) and fold 0 relabelled t."""
    if version == "v1":
        return df
    import pandas as pd
    s = pd.read_csv(OUT / "split_v2.csv").set_index("group").fold_v2
    out = df.copy()
    out["fold"] = out.group.map(s).values
    assert out.fold.notna().all()
    if version.startswith("v2r"):
        t = int(version[3:])
        assert t in (0, 1, 2, 3, 4)
        f = out.fold.values.copy()
        out["fold"] = np.where(f == t, 0, np.where(f == 0, t, f))
    else:
        assert version == "v2", version
    return out


def train_test_masks(df):
    test = (df["fold"] == HOLDOUT_FOLD).values
    return ~test, test
