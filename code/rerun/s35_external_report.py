"""Step 35: external-validation table N18 from the s23 results (v1, and v2 once its pre-registered run exists)
and the s24 label agreement. Reads only saved results; no inference.

  python s35_external_report.py  -> Doc/paper/tables/N18_external.md
"""
import pandas as pd

from common import CLASSES, OUT, ROOT
from s23_external import AGREE_FILE, AGREE_MIN, COARSE, LABEL_MAP, SUBSETS, XR, label_agreement

DST = ROOT / "Doc" / "paper" / "tables" / "N18_external.md"
NAME = {"skinredness": "skin redness"}


def ci(r, k, lo, hi):
    return "–" if pd.isna(r.get(k)) else f"{r[k]:.3f} [{r[lo]:.2f}, {r[hi]:.2f}]"


def f(v):
    return "–" if pd.isna(v) else f"{v:.2f}"


def model_tables(which, L):
    res = pd.read_csv(XR / f"external_{which}_models.csv")
    ex_f, cl_f = XR / f"external_{which}_extra.csv", XR / f"external_{which}_classes.csv"
    ex = pd.read_csv(ex_f) if ex_f.exists() else None
    cl = pd.read_csv(cl_f) if cl_f.exists() else None
    L.append(f"\n## Model set {which}\n")
    L.append(f"Source: `external/results/external_{which}_models.csv`"
             + (f", `external_{which}_extra.csv`, `external_{which}_classes.csv`" if ex is not None else "")
             + ". Seed mean of 5 seeds; [photo-clustered bootstrap 95% CI]. Fine = 6-class macro-F1 over the classes "
               "present; coarse = 3 groups (" + ", ".join(f"{g}: {'+'.join(v)}" for g, v in COARSE.items())
             + f"); agreement-restricted = macro-F1 over the classes whose label agreement is >= {AGREE_MIN}.\n")
    if (XR / f"external_{which}_preds_rerun.npz").exists() and not (XR / f"external_{which}_preds.npz").exists():
        L.append("Fine macro-F1 and per-class F1 are from the pre-registered run. That run did not save predictions, so "
                 "the coarse / agreement-restricted columns come from regenerated predictions (CPU, same models and "
                 "seeds): identical for the trained models; the two frozen baselines retrain their heads and differ "
                 "by <= 0.01 fine macro-F1 (`external/results/rescore_v1.log`).\n")
    if ex is None:
        L.append(f"**TODO:** run `python s23_external.py rescore {which}` for the coarse / agreement-restricted columns.\n")
    for model in dict.fromkeys(res.model):
        L.append(f"\n### {model}\n")
        L.append("| Subset | ROIs | Acc | Fine macro-F1 | Coarse macro-F1 | Agreement-restricted macro-F1 | "
                 + " | ".join(NAME.get(c, c) for c in CLASSES) + " |")
        L.append("|---|---|---|---|---|---|" + "---|" * len(CLASSES))
        for subset in SUBSETS:
            r = res[(res.model == model) & (res.subset == subset)].iloc[0]
            e = {} if ex is None else ex[(ex.model == model) & (ex.subset == subset)].iloc[0]
            bold = "**" if subset == "main" else ""
            L.append(f"| {bold}{subset}{bold} | {r.n_rois} | {r.acc:.3f} | {ci(r, 'mF1', 'ci95_low', 'ci95_high')} | "
                     f"{ci(e, 'coarse_mF1', 'coarse_ci95_low', 'coarse_ci95_high') if ex is not None else 'TODO'} | "
                     f"{ci(e, 'agree_mF1', 'agree_ci95_low', 'agree_ci95_high') if ex is not None else 'TODO'} | "
                     + " | ".join(f(r.get(f"f1_{c}")) for c in CLASSES) + " |")
        if cl is not None:
            c = cl[(cl.model == model) & (cl.subset == "main")].set_index(["level", "class"])
            L.append("\nMain subset, per class (precision / recall / F1, n): "
                     + "; ".join(f"{NAME.get(k, k)} {v.precision:.2f} / {v.recall:.2f} / {v.f1:.2f} ({v.n})"
                                 for (lv, k), v in c.iterrows() if lv == "fine")
                     + ". Coarse: " + "; ".join(f"{k} {v.f1:.2f} ({v.n})" for (lv, k), v in c.iterrows()
                                                if lv == "coarse") + ".")


def main():
    a = label_agreement()
    P = pd.read_csv(AGREE_FILE)
    m = P[(P.ext_class != "(none)") & (P.our_class != "(none)")]
    sets = [s for s in ("v1", "v2") if (XR / f"external_{s}_models.csv").exists()]
    L = ["# New table N18 — External validation (Facial Skin cohort)", "",
         "Test-only cohort: Facial Skin (Roboflow, MIT licence), never used for training, tuning or model choice; "
         "the evaluation protocol was pre-registered (`external/results/external_preregistration.json`). "
         "Headline subset: **main** = photos not from ACNE04. "
         f"Model sets reported: {', '.join(sets)}"
         + ("" if "v2" in sets else " (v2 = held-out half, pre-registered, not yet evaluated: **TODO**)") + ".", "",
         "## Why the external score drops: different labelling conventions", "",
         "Both datasets annotate some of the same photos (231 shared photos, matched by image registration; boxes "
         "paired at IoU >= 0.3). On those photos we can check how often the external annotators give a lesion the "
         "same class as our annotators did. They agree almost always on freckles, blackheads and skin redness. "
         "They mostly disagree on the acne types: what we call nodules they call papules or whiteheads, what we call "
         "dark spots they call acne scars, and many of our acne boxes are acne scars or papules to them. A model that "
         "learned our labels is therefore scored against a different convention on exactly these classes, so a "
         "large part of the drop in 6-class macro-F1 is a labelling difference, not a failure to see the lesion. "
         "Merging the acne-type classes into one group (coarse score), or keeping only the classes on which the two "
         "datasets agree (agreement-restricted score), removes most of this effect. Two limits: the coarse score is "
         "an easier task (it only separates acne-type lesions from freckles and redness), and blackheads, on which the "
         "labels do agree, are still often missed (low recall below), so not all of the drop is labelling.", "",
         "| Our class | Paired boxes | Same class in Facial Skin | Facial Skin labels for these boxes |",
         "|---|---|---|---|"]
    for c in CLASSES:
        top = m[m.our_class == c].ext_class.value_counts()
        mark = "**" if a.agreement[c] >= AGREE_MIN else ""
        L.append(f"| {NAME.get(c, c)} | {int(a.n_pairs[c])} | {mark}{a.agreement[c]:.2f}{mark} | "
                 + ", ".join(f"{k} {v}" for k, v in top.items()) + " |")
    L += ["", f"Source: `code/rerun/outputs/diagnose/label_agreement/pairs.csv` (s24). Same class = the external label "
              f"maps to ours via `external/cohort/label_map.json` ({', '.join(f'{k}→{v}' for k, v in LABEL_MAP['map'].items() if k != v)}); "
              "unmapped external labels (acne scar, whiteheads, vascular, ...) count as disagreement. "
              f"Bold: agreement >= {AGREE_MIN}, the classes used for the agreement-restricted score.",
          "", "Caveats: darkspot has only 5 boxes in the main subset (do not interpret its F1); external skin-redness "
              "boxes are cheek patches, ours cover the whole face; the acne04 subset may share patients with our "
              "training data and contains only acne-family classes, so its coarse score is a one-group F1."]
    for s in sets:
        model_tables(s, L)
    DST.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written", DST)


if __name__ == "__main__":
    main()
