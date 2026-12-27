#!/usr/bin/env python3
"""Exploratory analysis of the UCI Wine Quality dataset, aimed at the project
"Impact of Data Imputation Techniques on Ordinal Classification".

Usage (from src/):
    python eda_wine.py
    python eda_wine.py --red RED.csv --white WHITE.csv --out OUT_DIR

Outputs (in --out):
    summary.json                  all numbers
    summary.txt                   readable summary
    fig1_class_distribution.png
    fig2_feature_correlations.png
    fig3_imputability.png
    fig4_top_features_by_quality.png
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="The least populated class")

SEED = 0
TARGET = "quality"
NAMES = {"red": "Red wine", "white": "White wine"}
SHORT = {
    "fixed acidity": "fixed acidity", "volatile acidity": "volatile acidity",
    "citric acid": "citric acid", "residual sugar": "residual sugar",
    "chlorides": "chlorides", "free sulfur dioxide": "free SO2",
    "total sulfur dioxide": "total SO2", "density": "density", "pH": "pH",
    "sulphates": "sulphates", "alcohol": "alcohol", "quality": "quality",
}
C = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
         grid="#e1e0d9", axis="#c3c2b7", s1="#2a78d6", s2="#eb6834")
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b8302f"])


# ----------------------------------------------------------------------------- style
def setup_style():
    plt.rcParams.update({
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"], "font.family": "sans-serif", "font.size": 9,
        "text.color": C["ink"], "axes.labelcolor": C["ink2"], "axes.edgecolor": C["axis"],
        "axes.linewidth": 0.8, "xtick.color": C["axis"], "ytick.color": C["axis"],
        "xtick.labelcolor": C["ink2"], "ytick.labelcolor": C["ink2"],
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": C["grid"],
        "grid.linewidth": 0.6, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": C["ink"], "legend.frameon": False,
    })


def short(c):
    return SHORT.get(c, c)


# ----------------------------------------------------------------------------- data
def load(path):
    df = pd.read_csv(path, sep=None, engine="python")  # UCI files use ';'
    df.columns = [c.strip().strip('"').strip() for c in df.columns]
    if TARGET not in df.columns:
        raise ValueError(f"{path}: column '{TARGET}' not found; columns = {list(df.columns)}")
    return df


# ----------------------------------------------------------------------------- analyses
def overview(df):
    X = df.drop(columns=TARGET)
    dup = df.duplicated()
    n_label_conflicts = int((df.groupby(list(X.columns))[TARGET].nunique() > 1).sum())
    return dict(rows=len(df), features=X.shape[1], missing_cells=int(df.isna().sum().sum()),
                duplicate_rows=int(dup.sum()), duplicate_pct=round(100 * dup.mean(), 1),
                rows_after_dedup=int((~dup).sum()),
                feature_vectors_with_conflicting_labels=n_label_conflicts)


def class_distribution(y):
    vc = y.value_counts().sort_index()
    return {int(k): int(v) for k, v in vc.items()}


def feature_stats(X):
    q1, q3 = X.quantile(.25), X.quantile(.75)
    iqr = q3 - q1
    mild = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
    ext = (X < q1 - 3 * iqr) | (X > q3 + 3 * iqr)
    st = pd.DataFrame({
        "mean": X.mean(), "std": X.std(), "min": X.min(), "median": X.median(),
        "max": X.max(), "skew": X.skew(), "n_unique": X.nunique(),
        "zeros_pct": 100 * (X == 0).mean(),
        "outliers_1.5iqr_pct": 100 * mild.mean(), "outliers_3iqr_pct": 100 * ext.mean(),
    })
    return st, float(100 * mild.any(axis=1).mean())


def top_pairs(corr, k=6):
    cols = corr.columns
    pairs = [(cols[i], cols[j], corr.iloc[i, j])
             for i in range(len(cols)) for j in range(i + 1, len(cols))]
    pairs.sort(key=lambda t: -abs(t[2]))
    return [dict(a=a, b=b, rho=round(float(r), 3)) for a, b, r in pairs[:k]]


def imputability(X):
    """CV R^2 of predicting each feature from the other features (target not used).
    Linear ~ what MICE with linear models can exploit; RF ~ a non-linear imputer.
    R^2 near 0 means mean/median imputation is about as good as it gets."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in X.columns:
        others, t = X.drop(columns=col), X[col]
        lin = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                              others, t, cv=kf, scoring="r2").mean()
        rf = cross_val_score(RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                   n_jobs=-1, random_state=SEED),
                             others, t, cv=kf, scoring="r2").mean()
        out[col] = dict(r2_linear=round(float(lin), 3), r2_rf=round(float(rf), 3))
    return out


def ordinal_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    per_class_mae = {int(c): float(np.abs(p[y == c] - c).mean()) for c in np.unique(y)}
    return dict(accuracy=round(accuracy_score(y, p), 3),
                mae=round(mean_absolute_error(y, p), 3),
                amae=round(float(np.mean(list(per_class_mae.values()))), 3),
                macro_f1=round(f1_score(y, p, average="macro", zero_division=0), 3),
                qwk=round(cohen_kappa_score(y, p, weights="quadratic"), 3),
                per_class_mae={k: round(v, 2) for k, v in per_class_mae.items()})


def baselines(X, y):
    """Complete-data (0% missing) reference scores, stratified 5-fold CV."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = {"majority_class": ordinal_metrics(y, np.full(len(y), y.mode()[0]))}
    p = cross_val_predict(RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                 random_state=SEED), X, y, cv=skf)
    res["rf_classifier"] = ordinal_metrics(y, p)
    p = cross_val_predict(RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                random_state=SEED), X, y, cv=skf)
    res["rf_regressor_rounded"] = ordinal_metrics(
        y, np.clip(np.rint(p), y.min(), y.max()).astype(int))
    return res


def red_vs_white_shift(red, white):
    feats = [c for c in red.columns if c != TARGET]
    out = {}
    for c in feats:
        pooled = np.sqrt((red[c].var() + white[c].var()) / 2)
        out[c] = round(float((white[c].mean() - red[c].mean()) / pooled), 2)
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


# ----------------------------------------------------------------------------- figures
def fig_class_distribution(dfs, path):
    allq = sorted(set().union(*[set(d[TARGET].unique()) for d in dfs.values()]))
    fig, axes = plt.subplots(1, len(dfs), figsize=(4.2 * len(dfs), 3.0), sharey=False)
    for ax, (k, d) in zip(np.atleast_1d(axes), dfs.items()):
        vc = d[TARGET].value_counts().reindex(allq, fill_value=0)
        bars = ax.bar([str(q) for q in allq], vc.values, color=C["s1"], width=0.72)
        for b, v in zip(bars, vc.values):
            pct = 100 * v / vc.sum()
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n{pct:.1f}%" if v else "0",
                    ha="center", va="bottom", fontsize=7.5, color=C["ink2"])
        ax.set_title(f"{NAMES.get(k, k)} (n = {len(d)})", loc="left")
        ax.set_xlabel("quality score")
        ax.set_ylabel("samples")
        ax.set_ylim(0, vc.max() * 1.25)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_correlations(corrs, path):
    fig, axes = plt.subplots(1, len(corrs), figsize=(5.4 * len(corrs) + 1.2, 5.4),
                             constrained_layout=True)
    im = None
    for idx, (ax, (k, corr)) in enumerate(zip(np.atleast_1d(axes), corrs.items())):
        labels = [short(c) for c in corr.columns]
        im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right")
        ax.set_yticks(range(len(labels)), labels if idx == 0 else [])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        for i in range(len(labels)):
            for j in range(len(labels)):
                r = corr.values[i, j]
                if i != j and abs(r) >= 0.3:
                    ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if abs(r) >= 0.6 else C["ink"])
        ax.set_title(f"{NAMES.get(k, k)}: Spearman correlation", loc="left")
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=C["ink2"], length=0)
    cb.set_label("Spearman rho (values printed where |rho| >= 0.30)", fontsize=7.5,
                 color=C["ink2"])
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_imputability(imps, path):
    fig, axes = plt.subplots(1, len(imps), figsize=(4.6 * len(imps), 4.0), sharey=True)
    order = None
    for ax, (k, imp) in zip(np.atleast_1d(axes), imps.items()):
        df = pd.DataFrame(imp).T
        if order is None:
            order = df["r2_rf"].sort_values().index.tolist()
        df = df.loc[order]
        y = np.arange(len(df))
        h = 0.36
        ax.barh(y + h / 2 + 0.01, df["r2_linear"].clip(lower=0), height=h, color=C["s1"],
                label="linear (≈ MICE)")
        ax.barh(y - h / 2 - 0.01, df["r2_rf"].clip(lower=0), height=h, color=C["s2"],
                label="random forest")
        ax.set_yticks(y, [short(c) for c in df.index])
        ax.set_xlim(0, 1)
        ax.set_xlabel("cross-validated R² from the other 10 features")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(NAMES.get(k, k), loc="left")
    np.atleast_1d(axes)[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("How predictable is each feature from the others?", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_top_features(dfs, target_corr, path, k=3):
    fig, axes = plt.subplots(len(dfs), k, figsize=(3.3 * k, 2.7 * len(dfs)), squeeze=False)
    for row, (name, d) in enumerate(dfs.items()):
        feats = target_corr[name].abs().sort_values(ascending=False).index[:k]
        qs = sorted(d[TARGET].unique())
        for col, f in enumerate(feats):
            ax = axes[row, col]
            data = [d.loc[d[TARGET] == q, f].values for q in qs]
            ax.boxplot(data, tick_labels=[str(q) for q in qs], widths=0.55, patch_artist=True,
                       showfliers=True,
                       boxprops=dict(facecolor="#b7d3f6", edgecolor=C["s1"], linewidth=1),
                       medianprops=dict(color="#104281", linewidth=1.6),
                       whiskerprops=dict(color=C["s1"], linewidth=1),
                       capprops=dict(color=C["s1"], linewidth=1),
                       flierprops=dict(marker="o", markersize=2, markerfacecolor=C["muted"],
                                       markeredgewidth=0, alpha=0.6))
            rho = target_corr[name][f]
            ax.set_title(f"{NAMES.get(name, name)}: {short(f)} (rho = {rho:+.2f})",
                         loc="left", fontsize=8.5)
            ax.set_xlabel("quality score")
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--red", default=str(root / "data" / "raw" / "winequality-red.csv"))
    ap.add_argument("--white", default=str(root / "data" / "raw" / "winequality-white.csv"))
    ap.add_argument("--out", default=str(root / "results" / "eda"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()

    dfs = {"red": load(args.red), "white": load(args.white)}
    summary, corrs, imps, tcorr = {}, {}, {}, {}
    lines = []
    for k, df in dfs.items():
        X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
        dd = df.drop_duplicates()
        Xd, yd = dd.drop(columns=TARGET), dd[TARGET].astype(int)
        st, any_out = feature_stats(X)
        corr = df.corr(method="spearman")
        corrs[k] = corr
        tcorr[k] = corr[TARGET].drop(TARGET)
        imps[k] = imputability(Xd)
        cd = class_distribution(y)
        s = dict(
            overview=overview(df),
            class_distribution=cd,
            imbalance_ratio_max_over_min=round(max(cd.values()) / min(cd.values()), 1),
            pct_in_two_largest_classes=round(100 * sum(sorted(cd.values())[-2:]) / len(y), 1),
            feature_stats=st.round(3).to_dict(orient="index"),
            rows_with_any_iqr_outlier_pct=round(any_out, 1),
            spearman_with_quality=tcorr[k].round(3).sort_values(key=abs, ascending=False).to_dict(),
            top_feature_pairs=top_pairs(corr.drop(index=TARGET, columns=TARGET)),
            imputability_r2=imps[k],
            baselines_with_duplicates=baselines(X, y),
            baselines_deduplicated=baselines(Xd, yd),
        )
        summary[k] = s

        lines.append(f"===== {NAMES[k]} =====")
        lines.append(json.dumps(s["overview"]))
        lines.append(f"classes: {cd}  | imbalance max/min = {s['imbalance_ratio_max_over_min']}"
                     f" | two largest classes = {s['pct_in_two_largest_classes']}%")
        lines.append("feature stats:\n" + st.round(3).to_string())
        lines.append(f"rows with any 1.5-IQR outlier: {any_out:.1f}%")
        lines.append("spearman with quality: " + json.dumps(s["spearman_with_quality"]))
        lines.append("top feature pairs: " + json.dumps(s["top_feature_pairs"]))
        lines.append("imputability R2 (dedup):\n" + pd.DataFrame(imps[k]).T.to_string())
        for tag in ("baselines_with_duplicates", "baselines_deduplicated"):
            lines.append(tag + ":")
            for m, v in s[tag].items():
                lines.append(f"  {m:22s} {json.dumps(v)}")
        lines.append("")

    summary["red_vs_white_standardized_mean_diff"] = red_vs_white_shift(dfs["red"], dfs["white"])
    lines.append("red vs white SMD (white - red): "
                 + json.dumps(summary["red_vs_white_standardized_mean_diff"]))

    fig_class_distribution(dfs, out / "fig1_class_distribution.png")
    fig_correlations(corrs, out / "fig2_feature_correlations.png")
    fig_imputability(imps, out / "fig3_imputability.png")
    fig_top_features(dfs, tcorr, out / "fig4_top_features_by_quality.png")

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
