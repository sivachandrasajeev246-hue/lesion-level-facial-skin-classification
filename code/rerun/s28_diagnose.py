"""Step 28: where does the reference model fail? Out-of-fold CV predictions of p2/c2_caug (seed 42) on split v2.

Only CV folds 1-4 are used (fold 0 = test is dropped right after loading and never read).
  A1  boundary ceiling: accuracy / macro-F1 after merging acne+nodules and the acne family
  A2  phone session vs ACNE04: confusion per source bucket; box side / contrast / colour per class; nearest centroid
  A3  cleanlab label-issue flags on split v2
  A4  worst photos; photo-weighted vs ROI-weighted metrics
Outputs: outputs/diagnose/problems/{summary.md, cleanlab_flags_v2.csv, worst_photos.csv, ...}
"""
import sys
from glob import glob

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import CLASSES, OUT, apply_split
from s04_models import metrics

PDIR = OUT / "diagnose" / "problems"
K = len(CLASSES)
FAM = [CLASSES.index(c) for c in ("acne", "blackhead", "darkspot", "nodules")]
A2_CLASSES = ["blackhead", "nodules", "acne", "darkspot"]
SOURCES = ["acne04", "phone", "web", "rosacea"]
EXPECT = {"accuracy": 0.746, "macro_f1": 0.707}


def source(g):
    if g.startswith("levle"):
        return "acne04"
    if g.startswith("rosacea"):
        return "rosacea"
    if g.startswith("photo_2024"):
        return "phone"
    return "web"


def md(df, index=True, fmt="{:.3f}"):
    """Minimal markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(out)


def load_oof(df):
    runs = glob(str(OUT.parent / "Checkpoints" / "p2" / "c2_caug__*"))
    assert len(runs) == 1, runs
    idx, prob = [], []
    for f in (1, 2, 3, 4):
        z = np.load(f"{runs[0]}/cv_{f}/seed_42/preds_eval.npz")
        assert (df.fold.values[z["eval_idx"]] == f).all(), f"fold {f}: eval_idx rows are not in v2 fold {f}"
        idx.append(z["eval_idx"])
        prob.append(z["eval_probs"])
    idx, prob = np.concatenate(idx), np.concatenate(prob).astype(np.float64)
    cv = np.flatnonzero(df.fold.values != 0)
    assert len(np.unique(idx)) == len(idx) and np.array_equal(np.sort(idx), cv), "OOF rows != CV rows"
    o = np.argsort(idx)
    return idx[o], prob[o], runs[0]


def merged(y, p, groups):
    m = np.arange(K)
    for g in groups:
        m[g] = g[0]
    ym, pm = m[y], m[p]
    labs = np.unique(m)
    return {"n_classes": len(labs), "accuracy": accuracy_score(ym, pm),
            "macro_f1": f1_score(ym, pm, average="macro", labels=labs), "errors": int((ym != pm).sum())}


def pair(t, p):
    return f"{CLASSES[t]}->{CLASSES[p]}"


def nearest_centroid(d, cols, min_n=20):
    """z-score cols on phone+ACNE04 CV rows; ACNE04 class centroids; distances from phone class centroids and the
    share of phone ROIs of each class whose nearest ACNE04 centroid is each class (plus ACNE04 self-assignment)."""
    s = d[d.src.isin(["acne04", "phone"])]
    Z = s[cols].values.astype(np.float64)
    Z = (Z - Z.mean(0)) / Z.std(0)
    a, ph, y = (s.src == "acne04").values, (s.src == "phone").values, s["class"].values
    acls = [c for c in range(K) if (a & (y == c)).sum() >= min_n]
    pcls = [c for c in range(K) if (ph & (y == c)).sum() >= min_n]
    C = np.stack([Z[a & (y == c)].mean(0) for c in acls])
    an = [f"a04:{CLASSES[c]}" for c in acls]
    dist = pd.DataFrame([np.linalg.norm(C - Z[ph & (y == c)].mean(0), axis=1) for c in pcls],
                        index=[f"phone:{CLASSES[c]}" for c in pcls], columns=an)
    dist["nearest_a04"] = [acls[i] for i in dist[an].values.argmin(1)]
    dist["nearest_a04"] = dist["nearest_a04"].map(lambda c: CLASSES[c])
    D = np.linalg.norm(Z[:, None, :] - C[None], axis=2)
    nn_cls = np.array(acls)[D.argmin(1)]
    rows = []
    for name, m in (("phone", ph), ("acne04", a)):
        for c in (pcls if name == "phone" else acls):
            sel = m & (y == c)
            rows.append({"roi_set": f"{name}:{CLASSES[c]}", "n": int(sel.sum()),
                         **{f"->a04:{CLASSES[k]}": (nn_cls[sel] == k).mean() for k in acls}})
    # within-source separation: pairwise distances between class centroids of the same source
    within = []
    for name, m, cl in (("acne04", a, acls), ("phone", ph, pcls)):
        cen = {c: Z[m & (y == c)].mean(0) for c in cl}
        for i, c1 in enumerate(cl):
            for c2 in cl[i + 1:]:
                within.append({"source": name, "pair": f"{CLASSES[c1]}-{CLASSES[c2]}",
                               "distance": float(np.linalg.norm(cen[c1] - cen[c2]))})
    return dist, pd.DataFrame(rows).set_index("roi_set"), pd.DataFrame(within)


def main():
    PDIR.mkdir(parents=True, exist_ok=True)
    base = ["image_path", "group", "class", "roi_w", "roi_h", "ita", "fold", "L_mean", "a_mean", "b_mean"]
    df = apply_split(pd.read_csv(OUT / "features.csv", usecols=base), "v2")
    v2 = pd.read_csv(OUT / "features_v2.csv", usecols=["con_L", "con_a", "con_b", "con_dE"])
    assert len(v2) == len(df)
    df = pd.concat([df, v2], axis=1)
    rows, probs, run = load_oof(df)
    d = df.loc[rows].copy()  # CV rows only (fold 0 dropped here)
    del df, v2
    d["row"] = rows
    y, p = d["class"].values, probs.argmax(1)
    d["pred"], d["correct"] = p, p == y
    d["src"] = d.group.map(source)
    d["side"] = np.maximum(d.roi_w, d.roi_h)
    d["log_side"] = np.log(d.side.clip(lower=1))
    E = int((~d.correct).sum())

    # ---------------- sanity check
    m = metrics(y, p)
    print(f"run {run}\nOOF CV rows {len(d)}  acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}", flush=True)
    bad = {k: round(m[k], 4) for k, v in EXPECT.items() if round(m[k], 3) != v}
    if bad:
        msg = f"SANITY CHECK FAILED: got {bad}, expected {EXPECT}. Stopping."
        (PDIR / "summary.md").write_text(msg + "\n")
        sys.exit(msg)
    S = [f"# s28 problem diagnosis (split v2, CV folds 1-4, out-of-fold)\n",
         f"Model: `{run}` seed 42, `preds_eval.npz` of cv_1..cv_4. {len(d)} CV ROIs, {d.group.nunique()} photos, "
         f"{E} errors. Sanity: accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f} "
         f"(expected {EXPECT['accuracy']} / {EXPECT['macro_f1']}: OK).\n",
         "Source buckets from `group`: `levle*` = acne04, `rosacea*` = rosacea, `photo_2024*` = phone, else web.\n"]

    # ---------------- A1 boundary ceiling
    ac, nd, bh, ds = (CLASSES.index(c) for c in ("acne", "nodules", "blackhead", "darkspot"))
    a1 = pd.DataFrame({"original (6 classes)": merged(y, p, []),
                       "(a) acne+nodules": merged(y, p, [[ac, nd]]),
                       "(b) acne family (acne+nodules+blackhead+darkspot)": merged(y, p, [[ac, nd, bh, ds]])}).T
    a1["errors"] = a1.errors.astype(int)
    a1["n_classes"] = a1.n_classes.astype(int)
    a1.index.name = "label space"
    err = d[~d.correct]
    in_fam = err["class"].isin(FAM) & err.pred.isin(FAM)
    an_share = ((err["class"].isin([ac, nd])) & (err.pred.isin([ac, nd]))).mean()
    pairs = err.groupby(["class", "pred"]).size().sort_values(ascending=False)
    pt = pd.DataFrame({"pair": [pair(t, q) for t, q in pairs.index], "errors": pairs.values,
                       "share_of_errors": pairs.values / E,
                       "within_family": [t in FAM and q in FAM for t, q in pairs.index]}).head(12)
    S += ["\n## A1 - boundary ceiling\n",
          "Same OOF predictions; labels and predictions both merged; macro-F1 over the merged label set.\n",
          md(a1.astype(object)), "",
          f"- Errors with true and predicted both in the acne family {{acne, blackhead, darkspot, nodules}}: "
          f"{int(in_fam.sum())} / {E} = **{in_fam.mean():.1%}** of all errors.",
          f"- Errors acne<->nodules alone: {an_share:.1%} of all errors.\n",
          "Top confusion pairs (true->pred):\n", md(pt, index=False)]

    # ---------------- A2 per source
    cnt = pd.crosstab(d.src, d["class"]).reindex(index=SOURCES, columns=range(K), fill_value=0)
    cnt.columns = CLASSES
    cnt["photos"] = d.groupby("src").group.nunique().reindex(SOURCES)
    cnt["total"] = cnt[CLASSES].sum(1)
    srow, rec, cm_long, cm_md = [], {}, [], []
    for s in SOURCES:
        x = d[d.src == s]
        present = sorted(x["class"].unique())
        e = x[~x.correct]
        srow.append({"source": s, "rois": len(x), "photos": x.group.nunique(), "accuracy": x.correct.mean(),
                     "macro_f1_present_classes": f1_score(x["class"], x.pred, average="macro", labels=present),
                     "errors": len(e), "share_of_all_errors": len(e) / E,
                     "within_family_share_of_its_errors": (e["class"].isin(FAM) & e.pred.isin(FAM)).mean()
                     if len(e) else np.nan})
        cm = confusion_matrix(x["class"], x.pred, labels=range(K))
        rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        rec[s] = {CLASSES[c]: (f"{rn[c, c]:.3f} (n={cm[c].sum()})" if cm[c].sum() else "-") for c in range(K)}
        t = pd.DataFrame(rn, index=CLASSES, columns=CLASSES).round(3)
        t.insert(0, "n", cm.sum(1))
        t = t[t.n > 0]
        t.index.name = "true \\ pred"
        cm_md += [f"\n**{s}** (row-normalised; n = true count)\n", md(t)]
        for i in range(K):
            for j in range(K):
                if cm[i].sum():
                    cm_long.append({"source": s, "true": CLASSES[i], "pred": CLASSES[j], "count": int(cm[i, j]),
                                    "row_share": rn[i, j]})
    pd.DataFrame(cm_long).to_csv(PDIR / "confusion_by_source.csv", index=False)
    srow = pd.DataFrame(srow).set_index("source")
    rec = pd.DataFrame(rec)
    rec.index.name = "class (recall)"

    feats = {"side": "max(roi_w, roi_h) px", "con_L": "lesion-minus-ring L* (SAM mask vs skin ring; <0 = darker)",
             "con_dE": "lesion-vs-ring CIELAB dE", "con_a": "lesion-minus-ring a* (>0 = redder)",
             "L_mean": "mean ROI-box L*", "a_mean": "mean ROI-box a*", "b_mean": "mean ROI-box b*"}
    frows, fmd = [], []
    for c in A2_CLASSES:
        for s in ("acne04", "phone"):
            x = d[(d.src == s) & (d["class"] == CLASSES.index(c))]
            r = {"class": c, "source": s, "n": len(x)}
            for f in feats:
                q = x[f].quantile([0.25, 0.5, 0.75]).values if len(x) else [np.nan] * 3
                r.update({f"{f}_q25": q[0], f"{f}_med": q[1], f"{f}_q75": q[2]})
            frows.append(r)
            fmd.append({"class": c, "source": s, "n": len(x),
                        **{f: f"{r[f + '_med']:.1f} [{r[f + '_q25']:.1f}, {r[f + '_q75']:.1f}]" for f in feats}})
    pd.DataFrame(frows).to_csv(PDIR / "features_phone_vs_acne04.csv", index=False)
    # same summary for every ACNE04 / phone class (reference for the 'looks like' question)
    allc = (d[d.src.isin(["acne04", "phone"])].groupby(["src", "class"])[list(feats)].median()
            .join(d[d.src.isin(["acne04", "phone"])].groupby(["src", "class"]).size().rename("n")))
    allc = allc[allc.n >= 20].reset_index()
    allc["class"] = allc["class"].map(lambda c: CLASSES[c])
    allc = allc[["src", "class", "n"] + list(feats)]

    spaces = {"size+contrast (log side, con_L, con_a, con_b)": ["log_side", "con_L", "con_a", "con_b"],
              "size+contrast+colour (+ L_mean, a_mean, b_mean)": ["log_side", "con_L", "con_a", "con_b",
                                                                  "L_mean", "a_mean", "b_mean"]}
    nc_md, nc_csv = [], []
    for name, cols in spaces.items():
        dist, assign, within = nearest_centroid(d, cols)
        nc_md += [f"\n**Feature space: {name}** (z-scored on phone+ACNE04 CV ROIs; ACNE04 class centroids with "
                  f"n>=20)\n", "Euclidean distance from each phone class centroid to each ACNE04 class centroid:\n",
                  md(dist), "", "Share of ROIs whose nearest ACNE04 centroid is each class (rows: ROI set; ACNE04 "
                  "rows = self-consistency baseline):\n", md(assign), "",
                  "Within-source distance between class centroids (same space):\n", md(within, index=False)]
        nc_csv.append(within.set_index("pair").assign(space=name, table="within_source_distance"))
        nc_csv.append(dist.assign(space=name, table="centroid_distance"))
        nc_csv.append(assign.assign(space=name, table="roi_nearest_share"))
    pd.concat(nc_csv).to_csv(PDIR / "nearest_centroid.csv")

    S += ["\n## A2 - phone session vs ACNE04\n", "Class counts per source (CV rows):\n", md(cnt), "",
          "Per-source summary (macro-F1 over the classes present in that source's labels):\n", md(srow), "",
          "Per-class recall by source:\n", md(rec), "\nRow-normalised confusion matrices by source:"] + cm_md
    S += ["\n### Box side, contrast, colour (median [q25, q75])\n",
          "Contrast measure chosen: **con_L** = mean L* of the SAM lesion mask minus mean L* of the surrounding skin "
          "ring (features_v2, s10_inputs.colour_stats); con_dE (CIELAB dE of the same pair) and con_a also shown. "
          "Lesion colour: L_mean/a_mean/b_mean = mean CIELAB of the whole ROI box (features.csv; no mask-only "
          "absolute colour is stored).\n",
          "\n".join(f"- `{k}`: {v}" for k, v in feats.items()), "", md(pd.DataFrame(fmd), index=False), "",
          "Medians for every ACNE04 / phone class with n>=20:\n", md(allc, index=False, fmt="{:.1f}"),
          "\n### Nearest-centroid check"] + nc_md

    # ---------------- A3 cleanlab
    issues = find_label_issues(y, probs, return_indices_ranked_by="self_confidence", n_jobs=1)
    fl = pd.DataFrame({"row": rows[issues], "class": y[issues], "pred": p[issues],
                       "self_conf": probs[issues, y[issues]], "flag_rank": np.arange(1, len(issues) + 1)})
    fl.to_csv(PDIR / "cleanlab_flags_v2.csv", index=False)
    d["flag"] = np.isin(rows, fl.row.values)
    nf = int(d.flag.sum())
    byc = d.groupby("class").agg(n=("flag", "size"), flagged=("flag", "sum"), share=("flag", "mean"))
    byc.index = [CLASSES[c] for c in byc.index]
    bys = d.groupby("src").agg(n=("flag", "size"), flagged=("flag", "sum"), share=("flag", "mean")).reindex(SOURCES)
    fpairs = fl.groupby(["class", "pred"]).size().sort_values(ascending=False).head(10)
    fpt = pd.DataFrame({"given->pred": [pair(t, q) for t, q in fpairs.index], "flags": fpairs.values,
                        "share_of_flags": fpairs.values / nf})

    # ---------------- A4 worst photos (computed here so A3 can use the top-10)
    g = d.groupby("group")
    ph = pd.DataFrame({"source": g.src.first(), "n_rois": g.size(), "n_image_files": g.image_path.nunique(),
                       "accuracy": g.correct.mean(),
                       "errors": g.correct.apply(lambda s: int((~s).sum())), "n_flagged": g.flag.sum()})
    ph["share_of_all_errors"] = ph.errors / E

    def main_conf(x):
        e = x[~x.correct]
        if not len(e):
            return ""
        vc = e.groupby(["class", "pred"]).size().sort_values(ascending=False)
        return f"{pair(*vc.index[0])} ({vc.iloc[0]}/{len(e)})"

    ph["main_confusion"] = g[["class", "pred", "correct"]].apply(main_conf)
    ph = ph.sort_values(["errors", "n_rois"], ascending=[False, False])
    ph.index.name = "group"
    worst = ph.head(20)[["source", "n_rois", "accuracy", "errors", "share_of_all_errors", "main_confusion",
                         "n_flagged", "n_image_files"]]
    worst.to_csv(PDIR / "worst_photos.csv")
    top10 = ph.index[:10]
    t10 = d[d.group.isin(top10)]
    t10_tab = ph.head(10)[["source", "n_rois", "errors", "n_flagged"]].copy()
    t10_tab["flagged_share"] = t10_tab.n_flagged / t10_tab.n_rois

    S += ["\n## A3 - cleanlab flags (split v2 OOF)\n",
          "`find_label_issues(y_cv, oof_probs_cv, return_indices_ranked_by='self_confidence')` (as s08, n_jobs=1). "
          f"File: `outputs/diagnose/problems/cleanlab_flags_v2.csv` (row = index into features.csv).\n",
          f"- Flagged: **{nf} / {len(d)} = {nf / len(d):.1%}** of CV ROIs.",
          f"- Flagged among errors: {int((d.flag & ~d.correct).sum())} / {E} = {(d.flag & ~d.correct).sum() / E:.1%}"
          f" of errors; flagged among correct predictions: {int((d.flag & d.correct).sum())}.",
          f"- Inside the 10 photos with most errors: {int(t10.flag.sum())} / {len(t10)} = **{t10.flag.mean():.1%}** "
          f"of their ROIs flagged; they hold {int(t10.flag.sum()) / nf:.1%} of all flags "
          f"and {(~t10.correct).sum() / E:.1%} of all errors.\n",
          "Per class:\n", md(byc), "", "Per source:\n", md(bys), "",
          "Top-10 error photos:\n", md(t10_tab), "", "Top flagged given->pred pairs:\n", md(fpt, index=False)]

    # ---------------- A4 tables
    w = 1.0 / d.groupby("group").group.transform("size").values
    wrows = []
    for s in ["all"] + SOURCES:
        msk = np.ones(len(d), bool) if s == "all" else (d.src == s).values
        yy, pp, ww = y[msk], p[msk], w[msk]
        labs = sorted(np.unique(yy))
        wrows.append({"subset": s, "rois": int(msk.sum()), "photos": d.group[msk].nunique(),
                      "acc_roi": accuracy_score(yy, pp), "acc_photo": np.average(yy == pp, weights=ww),
                      "mF1_roi": f1_score(yy, pp, average="macro", labels=labs),
                      "mF1_photo": f1_score(yy, pp, average="macro", labels=labs, sample_weight=ww)})
    wt = pd.DataFrame(wrows).set_index("subset")
    cum = ph.errors.cumsum().values / E
    n50 = int(np.searchsorted(cum, 0.5) + 1)
    S += ["\n## A4 - worst photos\n",
          f"- {len(ph)} CV photos; {int((ph.errors == 0).sum())} have zero errors; "
          f"{n50} photos ({n50 / len(ph):.1%}) hold 50% of all errors.",
          f"- Top-10 photos: {ph.errors.head(10).sum() / E:.1%} of errors, {ph.n_rois.head(10).sum() / len(d):.1%} "
          f"of ROIs. Top-20 photos: {ph.errors.head(20).sum() / E:.1%} of errors, "
          f"{ph.n_rois.head(20).sum() / len(d):.1%} of ROIs.\n",
          "Top 20 photos by error count (`worst_photos.csv`; n_image_files = distinct Roboflow image files in the "
          "photo group, >1 means augmented copies of the same source photo):\n", md(worst), "",
          "ROI-weighted vs photo-weighted (each photo's ROIs weighted 1/n_photo_rois; macro-F1 over classes present "
          "in the subset):\n", md(wt), "",
          "`cluster_bootstrap` from s04_models was not used: it compares two prediction sets on the same labels, "
          "and every comparison here is a single prediction set re-scored.\n"]

    (PDIR / "summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))


if __name__ == "__main__":
    main()
