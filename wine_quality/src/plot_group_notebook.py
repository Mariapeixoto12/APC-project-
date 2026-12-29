"""Figures and summary of the Wine runs with the group notebook code.

Reads results/group_notebook/results.csv (created by run_with_group_notebook.py) and writes
next to it:
    summary.csv               mean and std over the five seeds
    fig_mae_vs_rate.png       MAE vs % missing, one line per classifier (mean of the imputers)
    fig_nrmse_vs_rate.png     imputation error vs % missing, one line per imputer

Usage (from src/):
    python plot_group_notebook.py [RESULTS.csv]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, PURPLE, GRAY = \
    "#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#898781"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLFS = [("linear", "Linear regression (rounded)", ORANGE, "--"), ("logistic", "Logistic regression", PURPLE, ":"),
        ("ordinal", "Ordinal LR", BLUE, "-"),
        ("mlp_clf", "MLP", YELLOW, "--"), ("mlp_ordinal", "Ordinal MLP", AQUA, "-")]
IMPS = [("mean", "mean", ORANGE), ("knn", "kNN", AQUA), ("mice", "MICE", BLUE)]
MECHS = [("mcar", "MCAR"), ("mar", "MAR")]
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6,
})

path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parent.parent / "results" / "group_notebook" / "results.csv"
out = path.parent
df = pd.read_csv(path)

summary = (df.groupby(["classifier", "mechanism", "imputer", "missing_rate"])
             [["mae", "qwk", "acc", "macro_f1", "nrmse"]].agg(["mean", "std"]).round(4))
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.reset_index().to_csv(out / "summary.csv", index=False)

base = df[df.mechanism == "none"]
rates = [0, 10, 20, 40]

# MAE vs rate, one line per classifier
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, (mech, title) in zip(axes, MECHS):
    for clf, label, color, ls in CLFS:
        d = df[(df.mechanism == mech) & (df.classifier == clf)]
        y = [base[base.classifier == clf].mae.mean()] + \
            [d[(d.missing_rate - r / 100).abs() < 1e-9].mae.mean() for r in rates[1:]]
        ax.plot(rates, y, color=color, ls=ls, marker="o", ms=4, label=label)
    ax.set_title(f"Wine Quality, {title}", color=INK)
    ax.set_xticks(rates)
    ax.set_xlabel("Missing values in each of 3 columns (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("Test MAE (mean of 5 seeds)")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out / "fig_mae_vs_rate.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# NRMSE vs rate, one line per imputer (the imputation does not depend on the classifier)
imp = df[(df.mechanism != "none") & (df.classifier == "ordinal")]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, (mech, title) in zip(axes, MECHS):
    for key, label, color in IMPS:
        g = imp[(imp.mechanism == mech) & (imp.imputer == key)].groupby("missing_rate").nrmse.mean()
        ax.plot([r * 100 for r in g.index], g.values, color=color, marker="o", ms=4, label=label)
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_title(f"Wine Quality, {title}", color=INK)
    ax.set_xticks(rates[1:])
    ax.set_xlabel("Missing values in each of 3 columns (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("NRMSE on the removed cells")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out / "fig_nrmse_vs_rate.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("written to", out)
