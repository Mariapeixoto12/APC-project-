"""Figure 2 and the rows of Tables 2 and 3 of the report.

Inputs (default paths, run from report/):
  ../final_version/imputation_5seeds_results.xlsx       final notebook: Car and Mammographic
                                                        Mass, five seeds
  ../wine_quality/results/group_notebook/results.csv    Wine with the notebook code
                                                        (five seeds, duplicates removed)
Outputs (in figures/):
  fig_rates.pdf   Figure 2
  tab_mae20.tex   rows of Table 2 (pasted into report.tex)
  tab_f1.tex      rows of Table 3 (pasted into report.tex)

Usage (from report/):
  python make_report_figures.py
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.4, "pdf.fonttype": 42,
})
CLFS = [("linear", "Linear regr. (rounded)", ORANGE, "--"), ("logistic", "Logistic regr.", PURPLE, ":"),
        ("ordinal", "Ordinal LR", BLUE, "-"), ("mlp_clf", "MLP", YELLOW, "--"),
        ("mlp_ordinal", "Ordinal MLP", AQUA, "-")]
TEX = {"linear": "Linear regr.\\ (rounded)", "logistic": "Logistic regr.", "ordinal": "Ordinal LR",
       "mlp_clf": "MLP", "mlp_ordinal": "Ordinal MLP"}
RATES = [0.0, 0.1, 0.2, 0.4]


def f3(x):
    return f"{x + 1e-9:.3f}".lstrip("0")


def load(a):
    """One long table: dataset, classifier, mechanism, imputer, missing_rate, seed, metrics."""
    x = pd.read_excel(a.excel, sheet_name=["All_results", "Baseline"])
    runs = x["All_results"].rename(columns={"method": "imputer"})
    base = x["Baseline"].assign(mechanism="none", imputer="none", missing_rate=0.0)
    group = pd.concat([runs, base])
    car = group.query("dataset == 'Car Evaluation'")
    mammo = group.query("dataset == 'Mammographic Mass'")
    wine = pd.read_csv(a.wine)
    return {"Car": car, "Wine": wine, "Mammographic": mammo}


def table_mae(data):
    cols = [(m, i) for m in ["mcar", "mar"] for i in ["mean", "knn", "mice"]]
    blocks = []
    for ds, d in data.items():
        m = d[np.isclose(d.missing_rate, 0.2)].groupby(["classifier", "mechanism", "imputer"]).mae.mean()
        clfs = [c for c, *_ in CLFS if c in m.index.get_level_values(0)]
        v = {c: [round(m[(c, *k)] + 1e-9, 3) for k in cols] for c in clfs}
        best = [min(v[c][j] for c in clfs) for j in range(len(cols))]
        rows = []
        for n, c in enumerate(clfs):
            cells = [f"\\best{{{f3(z)}}}" if z == best[j] else f3(z) for j, z in enumerate(v[c])]
            lead = f"\\multirow{{{len(clfs)}}}{{*}}{{{ds}}}" if n == 0 else ""
            rows.append(f"{lead} & {TEX[c]} & " + " & ".join(cells) + r" \\")
        blocks.append("\n".join(rows))
    return "\n\\midrule\n".join(blocks) + "\n"


def table_f1(data):
    out = {c: [] for c, *_ in CLFS}
    for ds in ["Car", "Wine"]:
        m = data[ds].groupby(["classifier", "missing_rate"]).macro_f1.mean()
        for r in RATES:
            v = {c: round(m[(c, r)] + 1e-9, 3) for c, *_ in CLFS if (c, r) in m.index}
            for c in out:
                out[c].append("--" if c not in v else f"\\best{{{f3(v[c])}}}" if v[c] == max(v.values()) else f3(v[c]))
    name = {**TEX, "linear": "Linear (rounded)"}
    return "\n".join(f"{name[c]} & " + " & ".join(out[c]) + r" \\" for c in out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--excel", default=str(here.parent / "final_version" / "imputation_5seeds_results.xlsx"))
    ap.add_argument("--wine", default=str(here.parent / "wine_quality" / "results" / "group_notebook" / "results.csv"))
    ap.add_argument("--out", default=str(here / "figures"))
    a = ap.parse_args()
    data = load(a)
    open(f"{a.out}/tab_mae20.tex", "w").write(table_mae(data))
    open(f"{a.out}/tab_f1.tex", "w").write(table_f1(data))

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.6))
    for ax, ds, title in zip(axes, ["Car", "Wine", "Mammographic"],
                             ["Car Evaluation", "Wine Quality", "Mammographic Mass"]):
        m = data[ds].groupby(["classifier", "missing_rate"]).mae.mean()
        for c, label, color, ls in CLFS:
            if (c, 0.0) in m.index:
                ax.plot([100 * r for r in RATES], [m[(c, r)] for r in RATES], color=color, ls=ls,
                        marker="o", ms=2.6, lw=1.2, label=label)
        ax.set_title(title, color=INK)
        ax.set_xticks([0, 10, 20, 40])
        ax.set_xlabel("Missing values per column (%)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test MAE (mean of 5 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.52, 1.12),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(f"{a.out}/fig_rates.pdf", bbox_inches="tight")
    print("written")


if __name__ == "__main__":
    main()
