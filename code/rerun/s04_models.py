"""Step 4: classification heads on cached frozen embeddings (manuscript §3.6-3.7, Tables 7-9).

Experiments (all on the grouped holdout, 5 seeds each, test set never used during training):
  ablation     A1 CNN-only, A2 handcrafted-only DNN, A3 CNN + all handcrafted, Full CNN + GWO-PSO features
  fs_compare   fusion model with each feature-selection method
  backbones    CNN-only vs fusion for MobileNetV2 / EfficientNet-B0 / ConvNeXt-T / Swin-T / ViT-B
  protocol     full-image input + random ROI split (original code) vs ROI crop + grouped split
  robustness   brightness / blur / JPEG perturbed test ROIs
Plus significance (cluster bootstrap over source photos, McNemar), lesion-size and skin-tone breakdowns,
and permutation importance of the selected features.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

from common import CLASSES, EMB, NUM_CLASSES, OUT, SEEDS, load_features, set_seed, train_test_masks

RES = OUT / "results"
RES.mkdir(exist_ok=True)
FS = OUT / "feature_selection"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 15, 32, 1e-3
BACKBONES = ["mobilenetv2", "efficientnet_b0", "convnext_tiny", "swin_tiny", "vit_base"]


def head(kind, d_in):
    if kind == "cnn":
        return nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, NUM_CLASSES))
    if kind == "hc":
        return nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 64), nn.ReLU(),
                             nn.Linear(64, NUM_CLASSES))
    return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, NUM_CLASSES))


def train_predict(kind, Xtr, ytr, Xte_list, seed):
    set_seed(seed)
    model = head(kind, Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32, device=DEV), torch.tensor(ytr, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(EPOCHS):
        for b in torch.randperm(len(Xt), generator=g).split(BATCH):
            b = b.to(DEV)
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xt[b]), yt[b]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return [model(torch.tensor(X, dtype=torch.float32, device=DEV)).argmax(1).cpu().numpy() for X in Xte_list]


def metrics(y, p):
    out = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
           "weighted_f1": f1_score(y, p, average="weighted"), "macro_recall": recall_score(y, p, average="macro")}
    for c, f in zip(CLASSES, f1_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)):
        out[f"f1_{c}"] = f
    for c, r in zip(CLASSES, recall_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)):
        out[f"recall_{c}"] = r
    return out


class Data:
    def __init__(self):
        self.df, self.feat_cols = load_features()
        self.tr, self.te = train_test_masks(self.df)
        self.y = self.df["class"].values
        self.emb = {}
        self.fs = {p.stem: json.load(open(p))["selected"] for p in FS.glob("*.json") if p.stem != "baselines"}
        if (FS / "baselines.json").exists():
            b = json.load(open(FS / "baselines.json"))
            self.fs.update({k: v for k, v in b.items() if k != "k"})
            self.pca_k = b["k"]

    def E(self, name):
        if name not in self.emb:
            self.emb[name] = np.load(EMB / f"{name}.npy")
        return self.emb[name]

    def hc(self, cols, tr, te_frames):
        """Standardize handcrafted columns (fit on train only); 'pca' builds PCA components instead."""
        if cols == "pca":
            sc = StandardScaler().fit(self.df.loc[tr, self.feat_cols])
            pca = PCA(self.pca_k, random_state=42).fit(sc.transform(self.df.loc[tr, self.feat_cols]))
            f = lambda frame: pca.transform(sc.transform(frame[self.feat_cols]))
            return f(self.df[tr]), [f(fr) for fr in te_frames]
        sc = StandardScaler().fit(self.df.loc[tr, cols])
        return sc.transform(self.df.loc[tr, cols]), [sc.transform(fr[cols]) for fr in te_frames]


def run(D, label, kind, backbone, cols, tr=None, te=None, emb=None, extra_tests=None, keep_preds=False):
    tr = D.tr if tr is None else tr
    te = D.te if te is None else te
    E = D.E(backbone) if emb is None and backbone else emb
    te_frames = [D.df[te]] + [fr for _, fr, _ in (extra_tests or [])]
    parts_tr, parts_te = [], [[] for _ in te_frames]
    if kind in ("cnn", "fusion"):
        parts_tr.append(E[tr])
        parts_te[0].append(E[te])
        for i, (_, _, e) in enumerate(extra_tests or [], 1):
            parts_te[i].append(e)
    if kind in ("hc", "fusion"):
        h_tr, h_te = D.hc(cols, tr, te_frames)
        parts_tr.append(h_tr)
        for i, h in enumerate(h_te):
            parts_te[i].append(h)
    Xtr = np.hstack(parts_tr)
    Xte = [np.hstack(p) for p in parts_te]
    rows, preds = [], []
    for seed in SEEDS:
        ps = train_predict(kind, Xtr, D.y[tr], Xte, seed)
        preds.append(ps[0])
        names = ["clean"] + [n for n, _, _ in (extra_tests or [])]
        for n, p in zip(names, ps):
            rows.append({"experiment": label, "seed": seed, "test": n, **metrics(D.y[te], p)})
    print(f"  {label}: macroF1 {np.mean([r['macro_f1'] for r in rows if r['test']=='clean']):.4f}", flush=True)
    return rows, (np.array(preds) if keep_preds else None)


def summarize(rows):
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("experiment", "seed", "test")]
    g = df.groupby(["experiment", "test"], sort=False)[num]
    return g.mean().round(4).join(g.std().round(4), rsuffix="_std").reset_index()


def cluster_bootstrap(y, pa, pb, groups, n=2000, seed=0):
    """Macro-F1 difference (b - a), resampling source photos (clusters) with replacement; preds are seed x N."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug))])
        diffs.append(np.mean([f1_score(y[idx], b[idx], average="macro") - f1_score(y[idx], a[idx], average="macro")
                              for a, b in zip(pa, pb)]))
    diffs = np.array(diffs)
    return {"delta_macro_f1": float(np.mean([f1_score(y, b, average="macro") - f1_score(y, a, average="macro")
                                             for a, b in zip(pa, pb)])),
            "ci95_low": float(np.percentile(diffs, 2.5)), "ci95_high": float(np.percentile(diffs, 97.5)),
            "p_le_0": float((diffs <= 0).mean())}


def mcnemar_test(y, pa, pb):
    a, b = (pa == y), (pb == y)
    t = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return {"a_only_correct": t[0][1], "b_only_correct": t[1][0], "p_value": float(mcnemar(t, exact=False).pvalue)}


def subgroup_table(D, preds_by_model):
    te = D.df[D.te].reset_index(drop=True)
    size = np.where(np.maximum(te.roi_w, te.roi_h) < 64, "small(<64px)", "large(>=64px)")
    ita = pd.cut(te.ita, [-90, 10, 28, 41, 55, 90], labels=["brown/dark(<10)", "tan(10-28)", "intermediate(28-41)",
                                                           "light(41-55)", "very light(>55)"]).astype(str)
    rows = []
    for col, values in [("lesion_size", size), ("skin_tone_ITA", ita)]:
        for v in sorted(set(values)):
            m = values == v
            for name, P in preds_by_model.items():
                rows.append({"breakdown": col, "group": v, "n": int(m.sum()), "model": name,
                             "accuracy": np.mean([accuracy_score(te["class"][m], p[m]) for p in P]),
                             "macro_f1": np.mean([f1_score(te["class"][m], p[m], average="macro") for p in P])})
    return pd.DataFrame(rows).round(4)


def permutation_importance(D, cols, backbone="mobilenetv2", repeats=10):
    E = D.E(backbone)
    h_tr, (h_te,) = D.hc(cols, D.tr, [D.df[D.te]])
    Xtr, Xte = np.hstack([E[D.tr], h_tr]), np.hstack([E[D.te], h_te])
    y = D.y[D.te]
    rng = np.random.RandomState(0)
    rows = []
    for seed in SEEDS:
        set_seed(seed)
        model = head("fusion", Xtr.shape[1]).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        Xt, yt = torch.tensor(Xtr, dtype=torch.float32, device=DEV), torch.tensor(D.y[D.tr], device=DEV)
        g = torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            for b in torch.randperm(len(Xt), generator=g).split(BATCH):
                b = b.to(DEV)
                opt.zero_grad()
                nn.functional.cross_entropy(model(Xt[b]), yt[b]).backward()
                opt.step()
        model.eval()
        pred = lambda X: model(torch.tensor(X, dtype=torch.float32, device=DEV)).argmax(1).cpu().numpy()
        with torch.no_grad():
            base = f1_score(y, pred(Xte), average=None, labels=range(NUM_CLASSES))
            for j, c in enumerate(cols):
                drops = []
                for _ in range(repeats):
                    Xp = Xte.copy()
                    Xp[:, E.shape[1] + j] = rng.permutation(Xp[:, E.shape[1] + j])
                    drops.append(base - f1_score(y, pred(Xp), average=None, labels=range(NUM_CLASSES)))
                rows.append({"seed": seed, "feature": c, **{f"dF1_{k}": v for k, v in zip(CLASSES, np.mean(drops, 0))}})
    out = pd.DataFrame(rows).drop(columns="seed").groupby("feature").mean()
    out["dF1_macro"] = out.mean(axis=1)
    return out.sort_values("dF1_macro", ascending=False).round(4)


def main():
    D = Data()
    main_fs = "hybrid_bal_wf1"
    allf = D.feat_cols
    rows, report = [], {}

    print("== ablation (MobileNetV2, frozen) ==")
    r, pA1 = run(D, "A1 CNN only", "cnn", "mobilenetv2", None, keep_preds=True); rows += r
    r, _ = run(D, "A2 Handcrafted only (DNN)", "hc", None, allf); rows += r
    r, pA3 = run(D, "A3 CNN + all handcrafted", "fusion", "mobilenetv2", allf, keep_preds=True); rows += r
    r, pFull = run(D, "Full CNN + GWO-PSO features", "fusion", "mobilenetv2", D.fs[main_fs], keep_preds=True); rows += r
    summarize(rows).to_csv(RES / "ablation.csv", index=False)

    print("== feature-selection comparison (fusion, MobileNetV2) ==")
    fs_rows = []
    for name in ["hybrid_bal_wf1", "hybrid_imb_wf1", "gwo_bal_wf1", "pso_bal_wf1", "hybrid_bal_mf1",
                 "hybrid_fusion_mf1", "selectkbest_mi", "rfe_rf", "mrmr", "pca"]:
        if name == "pca" or name in D.fs:
            r, _ = run(D, f"fusion[{name}]", "fusion", "mobilenetv2", "pca" if name == "pca" else D.fs[name])
            fs_rows += r
    summarize(fs_rows).to_csv(RES / "fs_comparison.csv", index=False)

    print("== backbones ==")
    bb_rows = []
    for bb in BACKBONES:
        if (EMB / f"{bb}.npy").exists():
            r, _ = run(D, f"{bb} CNN only", "cnn", bb, None); bb_rows += r
            r, _ = run(D, f"{bb} + GWO-PSO features", "fusion", bb, D.fs[main_fs]); bb_rows += r
    summarize(bb_rows).to_csv(RES / "backbones.csv", index=False)

    print("== protocol: original (full image, random ROI split) vs corrected ==")
    pr_rows = []
    tr_r, te_r = train_test_split(np.arange(len(D.df)), test_size=0.2, stratify=D.y, random_state=42)
    trm, tem = np.zeros(len(D.df), bool), np.zeros(len(D.df), bool)
    trm[tr_r], tem[te_r] = True, True
    full = D.E("mobilenetv2_fullimage")
    for split_name, (a, b) in {"random ROI split": (trm, tem), "grouped split": (D.tr, D.te)}.items():
        for inp, E in [("full image", full), ("ROI crop", D.E("mobilenetv2"))]:
            r, _ = run(D, f"{inp} | {split_name} | CNN only", "cnn", None, None, a, b, E); pr_rows += r
            r, _ = run(D, f"{inp} | {split_name} | + GWO-PSO", "fusion", None, D.fs[main_fs], a, b, E); pr_rows += r
    summarize(pr_rows).to_csv(RES / "protocol.csv", index=False)

    print("== robustness ==")
    pert = pd.read_csv(OUT / "features_test_perturbed.csv")
    extra = []
    for kind in ["brightness", "blur", "jpeg"]:
        fr = pert[pert.perturbation == kind].set_index("row").loc[D.df.index[D.te]]
        extra.append((kind, fr, np.load(EMB / f"mobilenetv2_test_{kind}.npy")))
    rb_rows = []
    r, _ = run(D, "CNN only", "cnn", "mobilenetv2", None, extra_tests=extra); rb_rows += r
    r, _ = run(D, "CNN + GWO-PSO", "fusion", "mobilenetv2", D.fs[main_fs], extra_tests=extra); rb_rows += r
    summarize(rb_rows).to_csv(RES / "robustness.csv", index=False)

    print("== significance, subgroups, importance ==")
    y, groups = D.y[D.te], D.df.loc[D.te, "group"].values
    report["Full_vs_A1_bootstrap"] = cluster_bootstrap(y, pA1, pFull, groups)
    report["Full_vs_A3_bootstrap"] = cluster_bootstrap(y, pA3, pFull, groups)
    report["Full_vs_A1_mcnemar_seed42"] = mcnemar_test(y, pA1[0], pFull[0])
    json.dump(report, open(RES / "significance.json", "w"), indent=1)
    subgroup_table(D, {"A1 CNN only": pA1, "Full": pFull}).to_csv(RES / "subgroups.csv", index=False)
    permutation_importance(D, D.fs[main_fs]).to_csv(RES / "feature_importance.csv")

    pd.DataFrame(rows).to_csv(RES / "ablation_per_seed.csv", index=False)
    print(json.dumps(report, indent=1))
    print("done")


if __name__ == "__main__":
    main()
