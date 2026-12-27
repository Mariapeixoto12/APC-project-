"""Friedman test over the imputers (extended protocol), per wine and classifier.

Blocks = mechanism x rate x mask x fold; treatments = the five imputers.
Prints the mean rank of each imputer (1 = lowest MAE) and the p-value.

Usage (from src/):
    python friedman.py [RESULTS.csv]      default: ../results/extended/results.csv
"""
import sys

import pandas as pd
from scipy.stats import friedmanchisquare

from pathlib import Path
path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "extended" / "results.csv"
r = pd.read_csv(path)
r = r[(r.mechanism != "none") & (r.imputer != "none (native NaN)")]
for (ds, clf), g in r.groupby(["dataset", "classifier"]):
    w = g.pivot_table(index=["mechanism", "rate", "seed", "fold"], columns="imputer", values="MAE")
    w = w.dropna()
    stat, p = friedmanchisquare(*[w[c] for c in w.columns])
    ranks = w.rank(axis=1).mean().sort_values()
    print(f"{ds:18s} {clf:18s} blocks={len(w):3d} p={p:.2g}  ranks: " +
          ", ".join(f"{k} {v:.2f}" for k, v in ranks.items()))
# imputation error ranks (NRMSE), same blocks
e = r.drop_duplicates(["dataset", "mechanism", "rate", "seed", "fold", "imputer"])
for ds, g in e.groupby("dataset"):
    w = g.pivot_table(index=["mechanism", "rate", "seed", "fold"], columns="imputer", values="NRMSE").dropna()
    stat, p = friedmanchisquare(*[w[c] for c in w.columns])
    print(f"{ds:18s} NRMSE              blocks={len(w):3d} p={p:.2g}  ranks: " +
          ", ".join(f"{k} {v:.2f}" for k, v in w.rank(axis=1).mean().sort_values().items()))
