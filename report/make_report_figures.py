"""Figure 2 and the rows of Table 2 of the report.

Inputs (default paths, run from report/):
  ../results.csv                                        group notebook: 3 datasets, 20 %, seed 42
  data/car_5seeds_from_notebook.csv                     Car five-seed table, copied from the
                                                        printed output of the group notebook
                                                        (mean and kNN); the Car baseline without
                                                        removed values (CAR_BASE below) comes from
                                                        the same notebook
  ../wine_quality/results/group_notebook/results.csv    Wine runs with the notebook code
                                                        (5 seeds, duplicates removed)
Outputs (in figures/):
  fig_rates.pdf / fig_rates.png   Figure 2
  tab_seed42.tex                  rows of Table 2 (pasted into report.tex)

Usage (from report/):
  python make_report_figures.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.4, "pdf.fonttype": 42,
})
CLFS = [("linear", "Linear regr. (rounded)", ORANGE, "--"), ("ordinal", "Ordinal LR", BLUE, "-"),
        ("mlp_clf", "MLP", YELLOW, "--"), ("mlp_ordinal", "Ordinal MLP", AQUA, "-")]
LABEL_TEX = {"linear": "Linear regr.\\ (rounded)", "ordinal": "Ordinal LR", "mlp_clf": "MLP",
             "mlp_ordinal": "Ordinal MLP"}
# Baseline without removed values, Car, five seeds (output of the group notebook, section 9)
CAR_BASE = {"linear": 0.290, "ordinal": 0.224, "mlp_clf": 0.105, "mlp_ordinal": 0.083}


def f3(x):
    return f"{x:.3f}".lstrip("0")


def main():
    ap = argparse.ArgumentParser()
    here = __import__("pathlib").Path(__file__).resolve().parent
    ap.add_argument("--results", default=str(here.parent / "results.csv"))
    ap.add_argument("--car", default=str(here / "data" / "car_5seeds_from_notebook.csv"))
    ap.add_argument("--wine", default=str(here.parent / "wine_quality" / "results" / "group_notebook" / "results.csv"))
    ap.add_argument("--out", default=str(here / "figures"))
    a = ap.parse_args()

    # Table: group results at 20 %, seed 42; bold = best classifier in each column of a dataset
    r = pd.read_csv(a.results)
    m = r.groupby(["dataset", "classifier", "mechanism", "imputer"]).mae.mean()
    cols = [(mm, i) for mm in ["mcar", "mar"] for i in ["mean", "knn", "mice"]]
    lines = []
    for k, ds in enumerate(["Car Evaluation", "Wine Quality", "Mammographic Mass"]):
        vals = {c: [m[(ds, c, mm, i)] for mm, i in cols] for c, *_ in CLFS}
        best = [min(vals[c][j] for c, *_ in CLFS) for j in range(len(cols))]
        for row, (c, *_ ) in enumerate(CLFS):
            cells = [f"\\best{{{f3(v)}}}" if np.isclose(v, best[j]) else f3(v) for j, v in enumerate(vals[c])]
            lead = f"\\multirow{{4}}{{*}}{{{ds.split()[0]}}}" if row == 0 else ""
            lines.append(f"{lead} & {LABEL_TEX[c]} & " + " & ".join(cells) + r" \\")
        if k < 2:
            lines.append(r"\midrule")
    open(f"{a.out}/tab_seed42.tex", "w").write("\n".join(lines) + "\n")

    # Figure: MAE vs rate (mean of five seeds, of mean and kNN imputation, of MCAR and MAR)
    car = pd.read_csv(a.car)
    wine = pd.read_csv(a.wine)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.9))
    rates = [0, 10, 20, 40]
    for ax, title in zip(axes, ["Car Evaluation", "Wine Quality"]):
        for c, label, color, ls in CLFS:
            if title.startswith("Car"):
                g = car[car.classifier == c].groupby("missing_rate").mae_mean.mean()
                y = [CAR_BASE[c]] + [g[x] for x in [0.1, 0.2, 0.4]]
            else:
                d = wine[wine.classifier == c]
                y = [d[d.mechanism == "none"].mae.mean()] + \
                    [d[d.imputer.isin(["mean", "knn"]) & np.isclose(d.missing_rate, x)].mae.mean()
                     for x in [0.1, 0.2, 0.4]]
            ax.plot(rates, y, color=color, ls=ls, marker="o", ms=2.6, lw=1.2, label=label)
        ax.set_title(title, color=INK)
        ax.set_xticks(rates, ["0", "10", "20", "40"])
        ax.set_xlabel("Missing values per column (%)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test MAE (mean of 5 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.2))
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(f"{a.out}/fig_rates.pdf", bbox_inches="tight")
    fig.savefig(f"{a.out}/fig_rates.png", dpi=200, bbox_inches="tight")
    print("written")


if __name__ == "__main__":
    main()
