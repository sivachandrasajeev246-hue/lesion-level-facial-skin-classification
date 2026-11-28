"""Step 3: GWO-PSO feature selection on the TRAINING partition only (manuscript §3.4-3.5, Algorithm 1).

Leakage-safe: the holdout fold is never seen; inner CV is grouped by source photo and
oversampling (balanced setting) is applied only to the inner training folds.

Variants (CLI names):
  hybrid_bal_wf1   GWO->PSO, balanced, weighted-F1 fitness      (the manuscript's method)
  hybrid_imb_wf1   GWO->PSO, imbalanced, weighted-F1
  gwo_bal_wf1      GWO only (same evaluation budget)
  pso_bal_wf1      PSO only (same evaluation budget)
  hybrid_bal_mf1   GWO->PSO, balanced, macro-F1 fitness         (new: matches the primary metric)
  hybrid_fusion_mf1 GWO->PSO, fusion-aware macro-F1 fitness      (new: scores features by what they add to CNN embeddings)
  baselines        SelectKBest(MI), RFE(RF), mRMR with k = |hybrid_bal_wf1|
"""
import json
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from common import EMB, OUT, load_features, train_test_masks

P, T = 20, 15            # population size, iterations per stage
LAMBDA, K, TAU = 0.1, 3, 0.5
W, C1, C2 = 0.7, 1.5, 1.5
FS_DIR = OUT / "feature_selection"
FS_DIR.mkdir(exist_ok=True)


def oversample(idx, y, rng):
    cls, cnt = np.unique(y[idx], return_counts=True)
    parts = [idx]
    for c, n in zip(cls, cnt):
        members = idx[y[idx] == c]
        parts.append(rng.choice(members, cnt.max() - n, replace=True))
    return np.concatenate(parts)


class Fitness:
    def __init__(self, X, y, groups, balanced, metric, emb=None):
        self.X, self.y, self.d = X, y, X.shape[1]
        self.metric = "weighted" if metric == "wf1" else "macro"
        self.cache, self.evals = {}, 0
        rng = np.random.RandomState(42)
        self.folds = []
        for tr, va in StratifiedGroupKFold(K, shuffle=True, random_state=42).split(X, y, groups):
            tr_b = oversample(tr, y, rng) if balanced else tr
            extra = None
            if emb is not None:  # fusion-aware: per-fold PCA(64) of CNN embeddings, fitted on the inner train fold
                pca = PCA(64, random_state=42).fit(emb[tr])
                extra = (pca.transform(emb[tr_b]), pca.transform(emb[va]))
            self.folds.append((tr_b, va, extra))

    def __call__(self, mask):
        key = mask.tobytes()
        if key in self.cache:
            return self.cache[key]
        idx = np.flatnonzero(mask)
        scores = []
        for tr, va, extra in self.folds:
            Xtr, Xva = self.X[tr][:, idx], self.X[va][:, idx]
            if extra is None:
                clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
            else:
                sc = StandardScaler().fit(Xtr)
                Xtr, Xva = np.hstack([extra[0], sc.transform(Xtr)]), np.hstack([extra[1], sc.transform(Xva)])
                clf = LogisticRegression(max_iter=300)
            clf.fit(Xtr, self.y[tr])
            scores.append(f1_score(self.y[va], clf.predict(Xva), average=self.metric))
        fit = float(np.mean(scores) - LAMBDA * len(idx) / self.d)
        self.cache[key] = fit
        self.evals += 1
        return fit


def binarize(x):
    m = (x >= TAU).astype(np.int8)
    if m.sum() == 0:
        m[np.argmax(x)] = 1
    return m


def gwo(fit, pos, iters, rng, hist):
    d = pos.shape[1]
    fits = np.array([fit(binarize(p)) for p in pos])
    order = np.argsort(-fits)
    leaders, lead_fit = pos[order[:3]].copy(), fits[order[:3]].copy()
    hist.append(("init", float(fits.max()), float(lead_fit[0])))
    for t in range(1, iters + 1):
        a = 2 * (1 - t / iters)
        for i in range(len(pos)):
            cand = []
            for L in leaders:
                A = 2 * a * rng.rand(d) - a
                C = 2 * rng.rand(d)
                cand.append(L - A * np.abs(C * L - pos[i]))
            pos[i] = np.clip(np.mean(cand, axis=0), 0, 1)
        fits = np.array([fit(binarize(p)) for p in pos])
        pool = np.vstack([leaders, pos])
        pool_fit = np.concatenate([lead_fit, fits])
        order = np.argsort(-pool_fit)[:3]
        leaders, lead_fit = pool[order].copy(), pool_fit[order].copy()
        hist.append(("gwo", float(fits.max()), float(lead_fit[0])))
    return pos, leaders[0], lead_fit[0]


def pso(fit, pos, iters, rng, hist, gbest=None, gbest_fit=-np.inf):
    vel = np.zeros_like(pos)
    pbest = pos.copy()
    pbest_fit = np.array([fit(binarize(p)) for p in pos])
    if pbest_fit.max() > gbest_fit:
        gbest, gbest_fit = pbest[np.argmax(pbest_fit)].copy(), pbest_fit.max()
    if not hist:
        hist.append(("init", float(pbest_fit.max()), float(gbest_fit)))
    for _ in range(iters):
        it_best = -np.inf
        for i in range(len(pos)):
            r1, r2 = rng.rand(pos.shape[1]), rng.rand(pos.shape[1])
            vel[i] = W * vel[i] + C1 * r1 * (pbest[i] - pos[i]) + C2 * r2 * (gbest - pos[i])
            pos[i] = np.clip(pos[i] + vel[i], 0, 1)
            f = fit(binarize(pos[i]))
            it_best = max(it_best, f)
            if f > pbest_fit[i]:
                pbest[i], pbest_fit[i] = pos[i].copy(), f
            if f > gbest_fit:
                gbest, gbest_fit = pos[i].copy(), f
        hist.append(("pso", float(it_best), float(gbest_fit)))
    return gbest, gbest_fit


def run_variant(name, X, y, groups, feat_cols, emb):
    balanced = "_imb_" not in name
    metric = name.rsplit("_", 1)[1]
    fit = Fitness(X, y, groups, balanced, metric, emb if "fusion" in name else None)
    rng = np.random.RandomState(42)
    pos = rng.rand(P, X.shape[1])
    hist, t0 = [], time.time()
    if name.startswith("hybrid"):
        pos, best, best_fit = gwo(fit, pos, T, rng, hist)
        best, best_fit = pso(fit, pos, T, rng, hist, best.copy(), best_fit)
    elif name.startswith("gwo"):
        _, best, best_fit = gwo(fit, pos, 2 * T, rng, hist)
    else:
        best, best_fit = pso(fit, pos, 2 * T, rng, hist)
    sel = [feat_cols[i] for i in np.flatnonzero(binarize(best))]
    res = {"variant": name, "best_fitness": float(best_fit), "n_selected": len(sel), "selected": sel,
           "unique_evaluations": fit.evals, "minutes": round((time.time() - t0) / 60, 1),
           "history": [{"stage": s, "iter_best": a, "best_so_far": b} for s, a, b in hist]}
    json.dump(res, open(FS_DIR / f"{name}.json", "w"), indent=1)
    print(f"{name}: fitness {best_fit:.4f}, {len(sel)} features {sel} ({res['minutes']} min)", flush=True)


def mrmr(X, y, k):
    rel = mutual_info_classif(X, y, random_state=42)
    corr = np.abs(np.corrcoef(X, rowvar=False))
    chosen = [int(np.argmax(rel))]
    while len(chosen) < k:
        rest = [j for j in range(X.shape[1]) if j not in chosen]
        chosen.append(max(rest, key=lambda j: rel[j] - corr[j, chosen].mean()))
    return chosen


def run_baselines(X, y, feat_cols):
    k = json.load(open(FS_DIR / "hybrid_bal_wf1.json"))["n_selected"]
    Xs = StandardScaler().fit_transform(X)
    out = {"k": k}
    out["selectkbest_mi"] = [feat_cols[i] for i in SelectKBest(mutual_info_classif, k=k).fit(Xs, y).get_support(indices=True)]
    rfe = RFE(RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1), n_features_to_select=k).fit(Xs, y)
    out["rfe_rf"] = [feat_cols[i] for i in np.flatnonzero(rfe.support_)]
    out["mrmr"] = [feat_cols[i] for i in mrmr(Xs, y, k)]
    json.dump(out, open(FS_DIR / "baselines.json", "w"), indent=1)
    print("baselines:", out, flush=True)


def main():
    df, feat_cols = load_features()
    tr, _ = train_test_masks(df)
    X, y, groups = df.loc[tr, feat_cols].values, df.loc[tr, "class"].values, df.loc[tr, "group"].values
    emb = None
    for name in sys.argv[1:]:
        if name == "baselines":
            run_baselines(X, y, feat_cols)
            continue
        if "fusion" in name and emb is None:
            emb = np.load(EMB / "mobilenetv2.npy")[tr]
        run_variant(name, X, y, groups, feat_cols, emb)


if __name__ == "__main__":
    main()
