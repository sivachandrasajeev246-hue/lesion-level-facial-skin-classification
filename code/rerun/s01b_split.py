"""Step 1b: choose the grouped holdout whose per-class test share is closest to 20%.

Selection uses class labels only (no features, no model results). Candidates: every fold of
StratifiedGroupKFold(5) over 50 shuffling seeds. All five folds of the chosen seed are kept for CV.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import OUT

df = pd.read_csv(OUT / "features.csv")
y, g = df["class"].values, df["group"].values
totals = np.bincount(y)
best = None
for seed in range(50):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, g))
    for k, (_, te) in enumerate(folds):
        share = np.bincount(y[te], minlength=len(totals)) / totals
        dev = np.abs(share - 0.2).max()
        if best is None or dev < best[0]:
            best = (dev, seed, k, folds, share)

dev, seed, k, folds, share = best
fold = np.full(len(df), -1)
for j, (_, te) in enumerate(folds):
    fold[te] = (j - k) % 5  # chosen holdout becomes fold 0
df["fold"] = fold
df.to_csv(OUT / "features.csv", index=False)
te = df["fold"] == 0
print(f"seed {seed} fold {k}: max per-class deviation from 20% = {dev:.3f}")
print("per-class test share:", np.round(share, 3).tolist())
print(f"train {int((~te).sum())} / test {int(te.sum())} ({te.mean():.1%}); shared groups:",
      len(set(df.loc[te, 'group']) & set(df.loc[~te, 'group'])))
