"""Wine figure and table of the report, extended protocol.

Usage (from src/):
    python make_figures.py
    python make_figures.py --extended SUMMARY.csv --out DIR

Writes into DIR:
    fig_wine_imperr.pdf   imputation error vs MAE at 20%
    tab_wineclf.tex       classifiers on Wine
    numbers.txt           the numbers quoted in the text
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
})
WINES = [("winequality-red", "Red wine"), ("winequality-white", "White wine")]
IMP_STYLE = {"mean": (ORANGE, "o"), "median": (ORANGE, "s"), "kNN": (AQUA, "D"),
             "MICE linear": (BLUE, "^"), "MICE trees": (BLUE, "v")}
CLF_ORDER = [("Ordinal LR", "Ordinal LR"), ("Linear regression", "Linear regr.\\ (rounded)"),
             ("SVM", "SVM (RBF)"), ("RF", "RF classifier"),
             ("RF regression", "RF regr.\\ (rounded)"), ("MLP", "MLP"),
             ("HGB", "HGB, native NaN")]


def f3(x):
    return f"{x:.3f}".lstrip("0") if np.isfinite(x) else "--"


# ----------------------------------------------------------------------------- extended
def extended(path, out, notes):
    s = pd.read_csv(path)
    s["rate"] = s["rate"].astype(float)
    clf_main = "RF regression"

    # Figure: imputation error vs MAE at 20%
    ref = s[(s.imputer == "complete data") & (s.classifier == clf_main)].set_index("dataset").MAE_mean
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.95))
    for ax, (ds, title) in zip(axes, WINES):
        d = s[(s.dataset == ds) & (s.classifier == clf_main) & (s.rate == 0.2)]
        for imp, (color, mk) in IMP_STYLE.items():
            for mech, filled in [("MCAR", True), ("MAR", False)]:
                g = d[(d.imputer == imp) & (d.mechanism == mech)]
                ax.scatter(g.NRMSE_mean, g.MAE_mean, s=16, marker=mk, linewidth=0.9, zorder=3,
                           facecolor=color if filled else "white", edgecolor=color,
                           label=imp if filled else None)
        ax.axhline(ref[ds], color=INK2, ls=(0, (3, 2)), lw=0.8, zorder=2)
        ax.text(0.615, ref[ds] + 0.001, "complete data", color=INK2, fontsize=6.3, va="bottom")
        ax.text(0.04, 0.97, title, transform=ax.transAxes, ha="left", va="top",
                fontweight="bold", color=INK)
        ax.set_xlabel("Imputation error (NRMSE)")
        ax.set_xlim(0.6, 1.2)
        lo = min(ref[ds], d.MAE_mean.min()) - 0.01
        hi = max(d.MAE_mean.max(), ref[ds]) + 0.012
        ax.set_ylim(lo, max(hi, lo + 0.06))
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test MAE (rounded RF reg.)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.12),
               handletextpad=0.2, columnspacing=0.7)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(f"{out}/fig_wine_imperr.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_wine_imperr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Table: classifiers, complete vs imputed (mean over imputers, mechanisms, rates)
    comp = s[s.imputer == "complete data"].set_index(["classifier", "dataset"]).MAE_mean
    imp = s[(s.mechanism != "none") & (s.imputer != "none (native NaN)")]
    avg = imp.groupby(["classifier", "dataset"]).MAE_mean.mean()
    nat = s[s.imputer == "none (native NaN)"].groupby(["classifier", "dataset"]).MAE_mean.mean()
    rows = []
    best = {}
    for ds, _ in WINES:
        cand_c = {c: comp.get((c, ds), np.nan) for c, _ in CLF_ORDER}
        cand_i = {c: (nat if c == "HGB" else avg).get((c, ds), np.nan) for c, _ in CLF_ORDER}
        best[(ds, "c")] = min(cand_c, key=lambda c: cand_c[c] if np.isfinite(cand_c[c]) else 9)
        best[(ds, "i")] = min(cand_i, key=lambda c: cand_i[c] if np.isfinite(cand_i[c]) else 9)
    for c, label in CLF_ORDER:
        cells = []
        for ds, _ in WINES:
            vc = comp.get((c, ds), np.nan)
            vi = (nat if c == "HGB" else avg).get((c, ds), np.nan)
            cells.append(f"\\best{{{f3(vc)}}}" if best[(ds, "c")] == c else f3(vc))
            cells.append(f"\\best{{{f3(vi)}}}" if best[(ds, "i")] == c else f3(vi))
        if any(x != "--" for x in cells):
            rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    with open(f"{out}/tab_wineclf.tex", "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # Numbers quoted in the text
    notes.append("== EXTENDED (wine) ==")
    n_seeds = "see run settings"
    for ds, title in WINES:
        d = s[s.dataset == ds]
        notes.append(f"-- {title}")
        notes.append("NRMSE by imputer (mech x rate):\n" + d.drop_duplicates(["mechanism", "rate", "imputer"])
                     .pivot_table(index="imputer", columns=["mechanism", "rate"], values="NRMSE_mean").round(3).to_string())
        for clf in [clf_main, "Ordinal LR", "Linear regression"]:
            dd = d[d.classifier == clf]
            if len(dd):
                notes.append(f"MAE {clf} (mech x rate):\n" + dd.pivot_table(index="imputer", columns=["mechanism", "rate"],
                             values="MAE_mean").round(3).to_string())
                notes.append(f"MAE std {clf} (mech x rate):\n" + dd.pivot_table(index="imputer", columns=["mechanism", "rate"],
                             values="MAE_std").round(3).to_string())
        rr = d[(d.classifier == clf_main) & (d.mechanism != "none") & (d.imputer != "none (native NaN)")]
        notes.append(f"{clf_main} MAE by rate (mean over imputers, mechs): " +
                     rr.groupby("rate").MAE_mean.mean().round(3).to_dict().__repr__())
        # ordinal vs linear (paired over imputer x mech x rate)
        a = d[d.classifier == "Ordinal LR"].set_index(["imputer", "mechanism", "rate"]).MAE_mean
        b = d[d.classifier == "Linear regression"].set_index(["imputer", "mechanism", "rate"]).MAE_mean
        j = a.index.intersection(b.index)
        if len(j):
            diff = (b[j] - a[j])
            notes.append(f"Ordinal LR better than linear in {(diff > 0).sum()} of {len(diff)} settings; "
                         f"diff (lin - ord) min {diff.min():.3f} max {diff.max():.3f} mean {diff.mean():.3f}")
        # correlation NRMSE vs MAE across imputers within each mech x rate (Spearman)
        dd = d[(d.classifier == clf_main) & d.NRMSE_mean.notna()]
        cors = []
        for (m, r), g in dd.groupby(["mechanism", "rate"]):
            cors.append(g[["NRMSE_mean", "MAE_mean"]].corr(method="spearman").iloc[0, 1])
        notes.append(f"Spearman NRMSE vs MAE ({clf_main}) within mech x rate: " + ", ".join(f"{c:.2f}" for c in cors))
    notes.append("tab_wineclf:\n" + "\n".join(rows))


# ----------------------------------------------------------------------------- shared
CLFS = [("linear", "Linear regr.\\ (rounded)", ORANGE, "--"), ("ordinal", "Ordinal LR", BLUE, "-"),
        ("mlp_clf", "MLP", "#f2a600", "--"), ("mlp_ordinal", "Ordinal MLP", AQUA, "-")]
DSETS = ["Car Evaluation", "Wine Quality", "Mammographic Mass"]


def main():
    ap = argparse.ArgumentParser()
    root = __import__("pathlib").Path(__file__).resolve().parent.parent / "results" / "extended"
    ap.add_argument("--extended", default=str(root / "summary.csv"))
    ap.add_argument("--out", default=str(root))
    a = ap.parse_args()
    notes = []
    extended(a.extended, a.out, notes)
    open(f"{a.out}/numbers.txt", "w").write("\n\n".join(notes) + "\n")
    print("written to", a.out)


if __name__ == "__main__":
    main()
