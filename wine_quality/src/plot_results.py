#!/usr/bin/env python3
"""Figures from results/extended/results.csv (created by run_experiments.py).

    fig_mae_vs_rate.png     classification error (MAE) vs % missing, one line per imputer
    fig_nrmse_vs_rate.png   imputation error (NRMSE) vs % missing, one line per imputer
One row of panels per dataset, one column per mechanism. MAE is the mean over the
classifiers (or only --classifier), seeds and folds; the dashed line is the MAE with the
complete data (nothing removed).

Usage (from src/):
    python plot_results.py
    python plot_results.py --classifier "RF regression" --datasets winequality-red
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDER = ["mean", "median", "kNN", "MICE linear", "MICE trees", "DAE"]  # fixed colour per method


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 9.5,
        "axes.titleweight": "bold", "legend.frameon": False,
    })


def colours(imputers):
    known = [m for m in ORDER if m in imputers]
    extra = sorted(m for m in imputers if m not in ORDER)
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(known + extra)}


def panel_grid(datasets, mechanisms):
    fig, axes = plt.subplots(len(datasets), len(mechanisms), squeeze=False,
                             figsize=(3.4 * len(mechanisms), 2.7 * len(datasets)),
                             sharex=True, sharey="row")
    return fig, axes


def plot_metric(res, metric, ylabel, title, path, with_reference):
    datasets = list(dict.fromkeys(res.dataset))
    mechanisms = [m for m in ["MCAR", "MAR", "MNAR"] if m in set(res.mechanism)]
    imputers = [m for m in res.imputer.unique()
                if m not in ("complete data", "none (native NaN)")]
    col = colours(imputers)
    fig, axes = panel_grid(datasets, mechanisms)
    for i, ds in enumerate(datasets):
        d = res[res.dataset == ds]
        ref = d[d.imputer == "complete data"][metric].mean() if with_reference else None
        for j, mech in enumerate(mechanisms):
            ax = axes[i, j]
            m = d[d.mechanism == mech]
            for imp in [x for x in ORDER if x in imputers] + \
                       sorted(x for x in imputers if x not in ORDER):
                s = m[m.imputer == imp].groupby("rate")[metric].mean()
                if s.empty:
                    continue
                x, y = list(100 * s.index), list(s.values)
                if with_reference and pd.notna(ref):
                    x, y = [0] + x, [ref] + y
                ax.plot(x, y, color=col[imp], linewidth=2, marker="o", markersize=4.5,
                        markeredgecolor=SURFACE, markeredgewidth=1, label=imp)
            if with_reference and pd.notna(ref):
                ax.axhline(ref, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
            if metric == "NRMSE":
                ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
            ax.set_title(f"{ds} - {mech}", loc="left")
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            if i == len(datasets) - 1:
                ax.set_xlabel("% of values removed")
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks([0, 10, 20, 40] if with_reference else sorted(100 * m.rate.unique()))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=10, fontweight="bold")
    note = ("dashed line: complete data (nothing removed)" if with_reference
            else "dashed line at 1.0: about as good as imputing the mean")
    fig.text(0.01, -0.02, note, fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent / "results" / "extended" / "results.csv"))
    ap.add_argument("--classifier", default=None, help="default: mean over all except HGB")
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    style()

    res = pd.read_csv(args.results)
    if args.datasets:
        res = res[res.dataset.isin(args.datasets)]
    clf = res[res.classifier == args.classifier] if args.classifier else \
        res[res.classifier != "HGB"]
    who = args.classifier or "mean over classifiers"
    out = Path(args.results).parent
    plot_metric(clf, "MAE", "MAE (lower is better)",
                f"Classification error vs missing values ({who})",
                out / "fig_mae_vs_rate.png", with_reference=True)
    if "NRMSE" in res:
        imp = res.dropna(subset=["NRMSE"]).drop_duplicates(
            ["dataset", "mechanism", "rate", "seed", "fold", "imputer"])
        plot_metric(imp, "NRMSE", "NRMSE (lower is better)", "Imputation error vs missing values",
                    out / "fig_nrmse_vs_rate.png", with_reference=False)
        # does a better imputation give a better classification?
        g = clf.dropna(subset=["NRMSE"]).groupby(["dataset", "mechanism", "rate", "imputer"])[
            ["NRMSE", "MAE"]].mean().reset_index()
        print("Spearman correlation between imputation error and MAE "
              "(across imputers, within each dataset/mechanism/rate):")
        for (ds, mech, rate), grp in g.groupby(["dataset", "mechanism", "rate"]):
            if len(grp) >= 3:
                rho = spearmanr(grp.NRMSE, grp.MAE)[0]
                print(f"  {ds:20s} {mech:5s} {int(rate * 100):3d}%   rho = {rho:+.2f}")
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
