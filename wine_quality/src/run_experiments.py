#!/usr/bin/env python3
"""Main experiment: impute -> classify -> measure, for every file with missing values.

Reads what make_missing.py created:
    data/complete/<name>.csv  + <name>_info.json     the true values
    data/missing/manifest.csv + data/missing/<name>/*.csv
For each dataset, missing file (mechanism, rate, seed) and fold of a stratified K-fold:
    1. fit each imputer on the training rows (with their missing cells) and impute
       the training and test rows;
    2. imputation error: NRMSE on the removed cells of the test rows;
    3. train each classifier on the imputed training rows and predict the test rows;
    4. accuracy, MAE, AMAE, QWK and macro-F1.
References also included:
    - "complete data": the same classifiers on the data with nothing removed (0%);
    - "none (native NaN)": HistGradientBoosting trained directly on the data with
      missing values, without imputation.
All imputers and classifiers see exactly the same rows, folds and missing cells.

Outputs (in results/extended/ next to data/):
    results.csv   one line per dataset x file x fold x imputer x classifier
    summary.csv   mean and std over seeds and folds

Usage (from pipeline/):
    python run_experiments.py --datasets winequality-red winequality-white
    python run_experiments.py --datasets winequality-red --quick      # fast test run

Needs missingness.py and ordinal_models.py in the same folder.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingClassifier,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from missingness import error_rate, nrmse  # noqa: E402
from ordinal_models import OrdinalLogisticRegression, RoundedRegressor  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="The least populated class")


# ----------------------------------------------------------------------------- methods
def make_imputers(seed):
    """name -> object with fit(X) / transform(X). Add new methods here (e.g. the DAE)."""
    return {
        "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
        "median": SimpleImputer(strategy="median", keep_empty_features=True),
        "kNN": KNNImputer(n_neighbors=5, keep_empty_features=True),
        "MICE linear": IterativeImputer(max_iter=10, random_state=seed,
                                        keep_empty_features=True),
        "MICE trees": IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=30, min_samples_leaf=2, n_jobs=-1,
                                          random_state=seed),
            max_iter=4, random_state=seed, keep_empty_features=True),
    }


def make_classifiers(seed):
    """name -> scikit-learn classifier. Classes are ranks 0..K-1 in ordinal order."""
    return {
        "Ordinal LR": make_pipeline(StandardScaler(), OrdinalLogisticRegression(alpha=1.0)),
        "Linear regression": RoundedRegressor(make_pipeline(StandardScaler(), LinearRegression())),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "RF regression": RoundedRegressor(
            RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=seed)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
            n_iter_no_change=15, max_iter=500, random_state=seed)),
    }


# ----------------------------------------------------------------------------- metrics
def classification_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    per_class = [np.abs(p[y == c] - c).mean() for c in np.unique(y)]
    return dict(accuracy=accuracy_score(y, p), MAE=np.abs(p - y).mean(),
                AMAE=float(np.mean(per_class)),
                QWK=cohen_kappa_score(y, p, weights="quadratic"),
                macro_F1=f1_score(y, p, average="macro", zero_division=0))


# ----------------------------------------------------------------------------- data
def read_table(data_dir, info, path):
    sep = "," if info["separator"] == r"\s+" else info["separator"]
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def encode_features(df, info, categories):
    """Text table -> float matrix (NaN = missing). Categorical columns -> codes 0..n-1."""
    cols = []
    for c in info["features"]:
        s = df[c].replace("", np.nan)
        if c in categories:
            cols.append(s.map({v: i for i, v in enumerate(categories[c])}).astype(float))
        else:
            cols.append(pd.to_numeric(s, errors="coerce"))
    return np.column_stack(cols).astype(float)


def ordinal_target(values, order=None, min_class_size=0):
    """Target -> ranks 0..K-1. Classes with fewer than min_class_size rows are merged with
    their neighbour (rare extremes such as wine quality 3 or 9). Returns ranks, labels."""
    s = pd.Series(values)
    if order:
        unknown = set(s) - set(order)
        if unknown:
            raise ValueError(f"target values not in --target-order: {sorted(unknown)}")
        classes = list(order)
    else:
        num = pd.to_numeric(s, errors="coerce")
        if num.isna().any():
            raise ValueError("the target is text: give its order with --target-order "
                             "(e.g. --target-order unacc,acc,good,vgood)")
        s = num.astype(int) if np.all(np.mod(num, 1) == 0) else num
        classes = sorted(s.unique().tolist())
    groups = [[c] for c in classes]
    counts = [int((s == c).sum()) for c in classes]
    while min_class_size and len(groups) > 2 and min(counts) < min_class_size:
        i = int(np.argmin(counts))
        j = i + 1 if i == 0 else i - 1 if i == len(groups) - 1 else (
            i - 1 if counts[i - 1] <= counts[i + 1] else i + 1)
        a, b = sorted([i, j])
        groups[a:b + 1] = [groups[a] + groups[b]]
        counts[a:b + 1] = [counts[a] + counts[b]]
    rank = {c: r for r, g in enumerate(groups) for c in g}
    labels = [str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}" for g in groups]
    return s.map(rank).to_numpy(dtype=int), labels


# ----------------------------------------------------------------------------- one fold
def impute_fold(imputer, Xtr, Xte, cat_idx, n_cats):
    """Fit on train, impute train and test. Works on standardized data (kNN needs it)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(Xtr, axis=0), np.nanstd(Xtr, axis=0)
    mu, sd = np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    imputer.fit((Xtr - mu) / sd)
    out = [imputer.transform((X - mu) / sd) * sd + mu for X in (Xtr, Xte)]
    for X in out:  # categories: back to a valid code
        for j, k in zip(cat_idx, n_cats):
            X[:, j] = np.clip(np.rint(X[:, j]), 0, k - 1)
    return out


def run_classifiers(Xtr, ytr, Xte, yte, seed, names):
    rows = []
    for name, clf in make_classifiers(seed).items():
        if names and name not in names:
            continue
        t0 = time.time()
        try:
            pred = clf.fit(Xtr, ytr).predict(Xte)
            m = classification_metrics(yte, pred)
        except Exception as e:  # keep going; the error is recorded
            m = dict(error=f"{type(e).__name__}: {e}")
        rows.append(dict(classifier=name, **m, fit_seconds=round(time.time() - t0, 2)))
    return rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="names as in data/complete (e.g. winequality-red)")
    ap.add_argument("--data-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--out-dir", default=None, help="default: results/extended/ next to data/")
    ap.add_argument("--mechanisms", nargs="+", default=None, help="default: all found")
    ap.add_argument("--rates", type=float, nargs="+", default=None, help="default: all found")
    ap.add_argument("--seeds", type=int, default=None, help="use seeds 0..n-1 (default: all)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--imputers", nargs="+", default=None)
    ap.add_argument("--classifiers", nargs="+", default=None)
    ap.add_argument("--target-order", default=None,
                    help="order of text classes, comma separated (worst -> best)")
    ap.add_argument("--merge-small-classes", type=int, default=30,
                    help="merge classes with fewer rows than this with a neighbour (0 = no)")
    ap.add_argument("--quick", action="store_true", help="test run: 1 seed, 3 folds")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.folds = 1, 3

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir.parent / "results" / "extended"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(data_dir / "missing" / "manifest.csv")
    all_rows, t_start = [], time.time()

    for name in args.datasets:
        info = json.loads((data_dir / "complete" / f"{name}_info.json").read_text())
        complete = read_table(data_dir, info, data_dir / "complete" / f"{name}.csv")
        categories = {c: sorted(complete[c][complete[c] != ""].unique().tolist())
                      for c in info["features"] if info["columns"][c]["type"] == "categorical"}
        cat_idx = [info["features"].index(c) for c in categories]
        n_cats = [len(categories[c]) for c in categories]
        num_idx = [j for j in range(len(info["features"])) if j not in cat_idx]
        X_true = encode_features(complete, info, categories)
        order = args.target_order.split(",") if args.target_order else None
        y, labels = ordinal_target(complete[info["target"]], order, args.merge_small_classes)
        print(f"\n=== {name}: {X_true.shape[0]} rows, {X_true.shape[1]} features, "
              f"classes {labels} (sizes {np.bincount(y).tolist()})")

        files = manifest[manifest.dataset == name].copy()
        if args.mechanisms:
            files = files[files.mechanism.isin([m.upper() for m in args.mechanisms])]
        if args.rates:
            files = files[files.rate.round(4).isin([round(r, 4) for r in args.rates])]
        if args.seeds is not None:
            files = files[files.seed < args.seeds]
        seeds = sorted(files.seed.unique()) if len(files) else list(range(args.seeds or 1))
        jobs = [("none", 0.0, s, None) for s in seeds] + \
               [(r.mechanism, r.rate, r.seed, r.file) for r in files.itertuples()]

        for k, (mech, rate, seed, fname) in enumerate(jobs, 1):
            t_job = time.time()
            X = X_true if fname is None else encode_features(
                read_table(data_dir, info, data_dir / "missing" / fname), info, categories)
            skf = StratifiedKFold(args.folds, shuffle=True, random_state=int(seed))
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                base = dict(dataset=name, mechanism=mech, rate=rate, seed=seed, fold=fold,
                            classes="|".join(labels))
                if fname is None:  # reference: complete data, no imputation
                    for r in run_classifiers(X[tr], y[tr], X[te], y[te], seed, args.classifiers):
                        all_rows.append({**base, "imputer": "complete data", **r})
                else:
                    for imp_name, imp in make_imputers(seed).items():
                        if args.imputers and imp_name not in args.imputers:
                            continue
                        t0 = time.time()
                        Xtr_i, Xte_i = impute_fold(imp, X[tr], X[te], cat_idx, n_cats)
                        t_imp = round(time.time() - t0, 2)
                        removed = np.isnan(X[te]) & ~np.isnan(X_true[te])
                        err = dict(imputation_seconds=t_imp)
                        if num_idx:
                            err["NRMSE"] = nrmse(X_true[te][:, num_idx], Xte_i[:, num_idx],
                                                 removed[:, num_idx])[0]
                        if cat_idx:
                            err["cat_error_rate"] = float(np.nanmean(error_rate(
                                X_true[te][:, cat_idx], Xte_i[:, cat_idx], removed[:, cat_idx])))
                        for r in run_classifiers(Xtr_i, y[tr], Xte_i, y[te], seed,
                                                 args.classifiers):
                            all_rows.append({**base, "imputer": imp_name, **err, **r})
                # no imputation: gradient boosting handles NaN itself
                if not args.classifiers or "HGB" in args.classifiers:
                    hgb = HistGradientBoostingClassifier(random_state=int(seed))
                    t0 = time.time()
                    pred = hgb.fit(X[tr], y[tr]).predict(X[te])
                    all_rows.append({**base, "imputer": "complete data" if fname is None
                                     else "none (native NaN)", "classifier": "HGB",
                                     **classification_metrics(y[te], pred),
                                     "fit_seconds": round(time.time() - t0, 2)})
            label = "complete data" if fname is None else f"{mech} {int(round(rate * 100))}%"
            print(f"  [{k}/{len(jobs)}] {label} seed {seed}: {time.time() - t_job:.0f}s "
                  f"(total {(time.time() - t_start) / 60:.1f} min)")
        # save after every dataset, so a long run is never lost
        pd.DataFrame(all_rows).to_csv(out_dir / "results.csv", index=False)

    res = pd.DataFrame(all_rows)
    res.to_csv(out_dir / "results.csv", index=False)
    metrics = [c for c in ["MAE", "AMAE", "QWK", "macro_F1", "accuracy", "NRMSE",
                           "cat_error_rate"] if c in res]
    keys = ["dataset", "mechanism", "rate", "imputer", "classifier"]
    summary = res.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(out_dir / "summary.csv", index=False)

    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min.")
    main_clf = res[res.classifier != "HGB"]
    print("\nMAE (mean over the classifiers, seeds and folds; lower is better).")
    print("'complete data' = nothing removed (the best one can hope for):")
    print(main_clf.groupby(["dataset", "mechanism", "rate", "imputer"]).MAE.mean()
                  .unstack("imputer").round(3).to_string())
    print("\nMAE per classifier (mean over all files with missing values):")
    print(main_clf[main_clf.mechanism != "none"].groupby(["dataset", "classifier", "imputer"])
                  .MAE.mean().unstack("imputer").round(3).to_string())
    hgb = res[res.classifier == "HGB"]
    if len(hgb):
        print("\nHistGradientBoosting without imputation (native NaN) vs complete data, MAE:")
        print(hgb.groupby(["dataset", "mechanism", "rate"]).MAE.mean().round(3).to_string())
    if "NRMSE" in res:
        print("\nImputation error NRMSE (lower is better):")
        print(res.dropna(subset=["NRMSE"]).groupby(["dataset", "mechanism", "rate", "imputer"])
                 .NRMSE.mean().unstack("imputer").round(3).to_string())
    print(f"\nSaved: {out_dir / 'results.csv'} and {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
