"""Wine Quality with the code of the group notebook (shared protocol), outside Colab.

The group notebook (final_version/imputation_ordinal_classification_final.ipynb) is read as it is; this script runs its own function cells and changes
only these things, in memory (the notebook file is not modified):
- fetch_ucirepo returns the local wine files (same columns as ucimlrepo);
- if mord is not installed, logistic_at.LogisticAT (same all-threshold model) replaces
  mord.LogisticAT (the results in the repository use mord);
- load_wine removes the duplicate rows (15-19% of the wines are exact copies);
- run_experiment also returns the test rows before and after imputation, so the
  same runs give the imputation error (NRMSE on the removed cells).

Then it runs Wine Quality: baseline without removed values, and MCAR/MAR x mean/kNN/MICE
x 10/20/40 % x 5 seeds x the five classifiers of the notebook (about 20 min),
and saves one line per run plus the mean and standard deviation over the seeds.

Usage (from src/):
    python run_with_group_notebook.py              # all runs
    python run_with_group_notebook.py --quick      # one seed, 20 %
Options: --seeds 1 21 ...  --notebook PATH  --data-dir DIR  --out-dir DIR
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from mord import LogisticAT
except ImportError:
    from logistic_at import LogisticAT  # noqa: E402

ROOT = HERE.parent
ap = argparse.ArgumentParser(description="Wine Quality with the group notebook code")
ap.add_argument("--notebook", default=str(ROOT.parent / "final_version" / "imputation_ordinal_classification_final.ipynb"))
ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
ap.add_argument("--out-dir", default=str(ROOT / "results" / "group_notebook"))
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 21, 42, 100, 123])
ap.add_argument("--quick", action="store_true", help="one seed, 20 %% missing (test run)")
args = ap.parse_args()
NB, DATA, OUT_DIR = args.notebook, Path(args.data_dir), Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)
QUICK = args.quick
SEEDS = [1] if QUICK else args.seeds
RATES = [0.20] if QUICK else [0.10, 0.20, 0.40]


def fetch_ucirepo(id):
    if id != 186:
        raise ValueError("only Wine Quality (id 186) is available locally")
    d = pd.concat([pd.read_csv(DATA / "winequality-red.csv", sep=";"),
                   pd.read_csv(DATA / "winequality-white.csv", sep=";")], ignore_index=True)
    return types.SimpleNamespace(data=types.SimpleNamespace(
        features=d.drop(columns="quality"), targets=d[["quality"]]))


sys.modules["ucimlrepo"] = types.SimpleNamespace(fetch_ucirepo=fetch_ucirepo)
print("LogisticAT from", LogisticAT.__module__)

cells = ["".join(c["source"]) for c in json.load(open(NB))["cells"] if c["cell_type"] == "code"]


def find(marker):
    hits = [s for s in cells if marker in s]
    assert len(hits) == 1, (marker, len(hits))
    return hits[0]


def patch(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


g = {"display": print, "fetch_ucirepo": fetch_ucirepo, "LogisticAT": LogisticAT}
exec("import numpy as np\nimport pandas as pd\n"
     "from sklearn.model_selection import train_test_split\n"
     "from sklearn.pipeline import make_pipeline\n"
     "from sklearn.preprocessing import StandardScaler\n"
     "from sklearn.experimental import enable_iterative_imputer\n"
     "from sklearn.impute import IterativeImputer\n"
     "from sklearn.metrics import f1_score", g)

for marker in ["def split_dataset", "def introduce_mcar", "def introduce_mar", "MECHANISMS = {",
               "def make_mean_imputer", "def make_knn_imputer", "def make_mice_imputer",
               "def make_imputer", "def impute(", "def train(", "def train_ordinal",
               "def train_logistic", "MLP_CLF_PARAMS = {", "def train_mlp_clf", "class OrdinalMLP",
               "def train_model", "def tune_imputer", "def predict_classes", "def run_experiment",
               "def load_wine"]:
    src = find(marker)
    if marker == "def run_experiment":
        src = patch(src, '        "missing_info_test": info_test,\n    }',
                    '        "missing_info_test": info_test,\n'
                    '        "X_test_miss": X_test_miss,\n        "X_test_imp": X_test_imp,\n    }')
    if marker == "def load_wine":
        src = patch(src, '    y = pd.to_numeric(y, errors="coerce")\n\n    return X, y',
                    '    y = pd.to_numeric(y, errors="coerce")\n'
                    '    keep = ~pd.concat([X, y], axis=1).duplicated()\n'
                    '    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)\n'
                    '\n    return X, y')
    exec(src, g)

for name in ["split_dataset", "make_imputer", "run_experiment", "train_model",
             "predict_classes", "evaluate", "CLASSIFIERS", "X_wine", "y_wine"]:
    assert name in g, name
X, y = g["X_wine"], g["y_wine"]
print("Wine rows without duplicates:", len(X), "classifiers:", g["CLASSIFIERS"], flush=True)


def imputation_error(X_true, X_miss, X_imp):
    """NRMSE = RMSE / std of the column, on the cells removed by us, averaged over columns."""
    X_true = X_true.reset_index(drop=True)
    X_miss = X_miss.reset_index(drop=True)
    X_imp = pd.DataFrame(np.asarray(X_imp, dtype=float), columns=X_true.columns)
    nrmse, n_cells = [], 0
    for col in X_true.columns:
        deleted = X_true[col].notna() & X_miss[col].isna()
        if not deleted.any():
            continue
        true = X_true.loc[deleted, col].to_numpy(dtype=float)
        filled = X_imp.loc[deleted, col].to_numpy()
        n_cells += int(deleted.sum())
        spread = X_true[col].std()
        nrmse.append(np.sqrt(np.mean((filled - true) ** 2)) / spread if spread > 0 else np.nan)
    return {"nrmse": np.mean(nrmse) if nrmse else np.nan, "wrong_category": np.nan,
            "deleted_cells": n_cells}


def run_seed(seed):
    rows = []
    # baseline: no values removed
    X_tr, X_ev, X_te, y_tr, y_ev, y_te = g["split_dataset"](
        X, y, train_size=0.6, eval_size=0.2, test_size=0.2, random_state=seed)
    imp = g["make_imputer"]("mean")
    X_tr_imp, X_te_imp = imp.fit_transform(X_tr), imp.transform(X_te)
    for clf in g["CLASSIFIERS"]:
        model = g["train_model"](clf, X_tr_imp, y_tr, seed=seed)
        pred = g["predict_classes"](model, X_te_imp, y_tr.min(), y_tr.max())
        rows.append({"dataset": "Wine Quality", "classifier": clf, "mechanism": "none",
                     "imputer": "complete data", "missing_rate": 0.0, "seed": seed,
                     **g["evaluate"](y_te, pred)})
    for mech in ["mcar", "mar"]:
        for method in ["mean", "knn", "mice"]:
            for rate in RATES:
                for clf in g["CLASSIFIERS"]:
                    r = g["run_experiment"](X, y, method=method, mechanism=mech, missing_rate=rate,
                                            n_columns=3, classifier=clf, seed=seed)
                    X_true = X.loc[r["X_test_miss"].index]
                    rows.append({"dataset": "Wine Quality", "classifier": clf, "mechanism": mech,
                                 "imputer": method, "missing_rate": rate, "seed": seed,
                                 **r["test"],
                                 **imputation_error(X_true, r["X_test_miss"], r["X_test_imp"])})
    print("seed", seed, "done", flush=True)
    return rows


t0 = time.time()
rows = [row for seed in SEEDS for row in run_seed(seed)]
df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "results.csv", index=False)
summary = (df.groupby(["classifier", "mechanism", "imputer", "missing_rate"])
             [["mae", "qwk", "acc", "macro_f1", "nrmse"]].agg(["mean", "std"]).round(4))
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.reset_index().to_csv(OUT_DIR / "summary.csv", index=False)
print("saved results.csv and summary.csv in", OUT_DIR, f"({len(df)} runs, {time.time() - t0:.0f} s)")
print(df.groupby(["classifier", "missing_rate"]).mae.mean().unstack().round(3))
