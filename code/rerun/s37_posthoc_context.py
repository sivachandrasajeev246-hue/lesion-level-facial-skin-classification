"""Step 37: POST-HOC comparisons of the context ensemble on the split-v2 test fold (s22 predictions, no retraining).

s22 pre-registered each model against the paper baselines only; these pairs were not pre-registered and are
reported as post-hoc. Nothing is selected on them; the main model stays as declared.

  context vs main            is the best arm better than the deployable main model?
  context vs crop-only       same frozen DINOv2-S / ConvNeXt-T embeddings with vs without photo context
  context vs no-features     context vs the best single-lesion MobileNetV2
The same pairs are also scored on the external Facial Skin main subset (s23 v2 predictions).

  python s37_posthoc_context.py   -> results/posthoc_context.json
"""
import json

import numpy as np

from common import SEEDS
from s04_models import RES, cluster_bootstrap, mcnemar_test
from s14_final import member_dir
from s22_final_v2 import PREREG, data_v2

NAMES = {"main": "Improved MobileNetV2 (main)", "context": "Context ensemble", "crop": "Crop-only ensemble",
         "nohc": "Ablation: improved MobileNetV2 without handcrafted features"}
PAIRS = [("context", "main"), ("context", "crop"), ("context", "nohc")]


def per_seed_preds(D):
    te_idx = np.flatnonzero(D.te)
    out = {}
    for label, model in PREREG["models"].items():
        key = next(k for k, v in NAMES.items() if label.startswith(v))
        probs = []
        for member in model["members"]:
            zs = [np.load(member_dir(member) / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in SEEDS]
            assert all(np.array_equal(z["eval_idx"], te_idx) for z in zs)
            probs.append(np.stack([z["eval_probs"] for z in zs]))
        out[key] = np.mean(probs, 0).argmax(2)  # same member averaging as s22.evaluate
    return out


def external(res):
    """Same pairs on the Facial Skin main subset (s23 v2 predictions, 6-class macro-F1)."""
    import pandas as pd
    from s23_external import XO, XR
    z = np.load(XR / "external_v2_preds.npz")
    rois = pd.read_csv(XO / "rois.csv")
    P, rows = {}, None
    for key, name in NAMES.items():
        label = next(f.split("|")[0] for f in z.files if f.startswith(name) and f.endswith("|base|pred"))
        r = z[f"{label}|base|rows"]
        assert rows is None or np.array_equal(r, rows)
        rows, P[key] = r, z[f"{label}|base|pred"]
    ext = rois.loc[rows]
    m = (ext.subset == "main").values
    y, groups = ext["class"].values[m], ext.group.values[m]
    for a, b in PAIRS:
        res[f"external main subset: {NAMES[a]} vs {NAMES[b]}"] = cluster_bootstrap(y, P[b][:, m], P[a][:, m], groups)


def main():
    D = data_v2()
    y, groups = D.y[D.te], D.df.loc[D.te, "group"].values
    P = per_seed_preds(D)
    res = {"note": "post-hoc, not pre-registered; s22 test predictions, 5 seeds; delta = first - second"}
    for a, b in PAIRS:
        res[f"{NAMES[a]} vs {NAMES[b]}"] = {**cluster_bootstrap(y, P[b], P[a], groups),
                                            "mcnemar_seed42": mcnemar_test(y, P[b][0], P[a][0])}
    external(res)
    json.dump(res, open(RES / "posthoc_context.json", "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
