# Wine Quality — imputation and ordinal classification

Part of the group project *Impact of Data Imputation Techniques on Ordinal Classification*
(Introduction to Machine Learning, FEUP 2026/27). This folder holds the work on the
**Wine Quality** dataset (Maria Pereira Teixeira). Car Evaluation and Mammographic Mass are
in the shared notebook in the root of the repository.

We remove values from the complete data (MCAR and MAR), fill them in (imputation), train
ordinal and non-ordinal classifiers, and measure both the classification error and how
close the imputed values are to the true ones.

## Folder structure
```
wine_quality/
├── data/raw/                 UCI Wine Quality files (red and white, ";"-separated)
├── src/                      all scripts (run them from inside src/)
└── results/
    ├── eda/                  exploratory analysis (summary and figures)
    ├── group_notebook/       Wine with the code of the group notebook (5 seeds)
    └── extended/             extended protocol (5 imputers, 7 classifiers, 5-fold CV)
```

## Data
UCI Wine Quality: 1599 red and 4898 white Portuguese wines, 11 continuous physicochemical
features, quality score 3–9, no missing values.
- **Duplicates.** 240 red (15.0%) and 937 white (19.1%) rows are exact copies. If they are
  kept, copies of the same wine fall on both sides of the train–test split: with 5-fold
  cross-validation, a random forest reaches an MAE of 0.335 on red wine with the duplicates
  and 0.430 without them (white: 0.352 against 0.494). **All our runs remove them.**
- **Unbalanced classes.** Scores 5 and 6 cover 76.6% of the wines.
- **Some features are easy to predict from the others, others are not** (density: R² 0.83
  red, 0.96 white; sulphates: 0.29 and 0.08), so a model-based imputer should help only on
  some columns.

Run `python eda_wine.py` to recreate `results/eda/`.

## 1. Wine with the code of the group notebook
`src/run_with_group_notebook.py` reads the group notebook
(`../final_version/imputation_ordinal_classification_final.ipynb`) **as it is** and runs its own
function cells on the local files, so Wine uses exactly the same splits, missingness
(MCAR/MAR in three random columns), imputers (mean, kNN with k tuned on validation, MICE)
and classifiers (rounded linear regression, standard and ordinal logistic regression, MLP, ordinal MLP)
as the other datasets. It changes only these things, in memory — the notebook file is not
modified:
- the local CSV files replace `ucimlrepo`;
- if `mord` is not installed, `logistic_at.py`, a re-implementation of the same all-threshold
  model, replaces `mord.LogisticAT` (the results here use `mord`);
- duplicate rows are removed (red and white together: 6497 → 5318 rows);
- `run_experiment` also returns the test rows, to compute the imputation error
  (NRMSE = RMSE / standard deviation of the column, only on the removed cells).

```
cd src
python run_with_group_notebook.py          # 5 seeds x 10/20/40 % x MCAR/MAR x 3 imputers (about 20 min)
python run_with_group_notebook.py --quick  # one seed, 20 % (under a minute)
python plot_group_notebook.py              # summary.csv and figures in results/group_notebook/
```

## 2. Extended protocol
Red and white wines separately, duplicates removed, classes with fewer than 30 wines merged
with their neighbour (3 with 4 in both; 8 with 7 in red; 9 with 8 in white). Values are
removed from the whole table (MCAR; MAR with 30% complete driver columns and a logistic
model), at 10, 20 and 40% of all feature cells. Every method sees the same rows, folds and
removed cells, and each number is a mean over 15 test folds (stratified 5-fold CV × 3 masks).
- Imputers: mean, median, kNN (k = 5), MICE linear, MICE with extremely randomised trees.
- Classifiers: ordinal logistic regression (proportional odds), rounded linear regression,
  SVM (RBF), random forest classifier, rounded random forest regressor, MLP, and histogram
  gradient boosting trained on the incomplete data (no imputation).

```
cd src
# remove values: MCAR + MAR, 10/20/40 %, 5 masks each, duplicates removed (seconds)
python make_missing.py ../data/raw/winequality-red.csv ../data/raw/winequality-white.csv \
    --target quality --drop-duplicates --mechanisms MCAR MAR --rates 0.1 0.2 0.4 --seeds 5
# impute, classify, measure: 3 masks x 5 folds (about 1 hour on 2 CPU cores)
python run_experiments.py --datasets winequality-red winequality-white --seeds 3 --folds 5
python plot_results.py     # MAE and NRMSE vs missing rate
python make_figures.py     # figure and table of the report
python friedman.py         # Friedman test over the imputers
```
`make_missing.py` writes the generated files to `data/complete/` and `data/missing/`
(not committed; they are recreated in seconds).

## Main results

**With the group notebook code** (test MAE, mean of 5 seeds, of the three imputers and of
MCAR and MAR; 0% = no values removed):

| Classifier | 0% | 10% | 20% | 40% |
|---|---|---|---|---|
| Linear regression (rounded) | 0.523 | 0.525 | 0.526 | 0.530 |
| Logistic regression | 0.513 | 0.518 | 0.522 | 0.528 |
| Ordinal logistic regression | 0.517 | 0.521 | 0.525 | 0.529 |
| MLP | 0.493 | 0.503 | 0.506 | 0.515 |
| Ordinal MLP | 0.497 | 0.499 | 0.504 | 0.509 |

- kNN and MICE reconstruct the removed values much better than the mean (NRMSE 0.61 against
  1.01), but at 20% the imputers change the MAE by at most 0.007 for the linear and logistic models and
  0.013 for the MLPs, within the variation between seeds (0.004–0.024).
- Ordinal logistic regression beats rounded linear regression in 15 of 18 settings, but by
  at most 0.005; standard logistic regression beats the ordinal one in 14 of 18, by 0.002 on average; the ordinal MLP beats the MLP in 14 of 18.

![MAE vs missing rate](results/group_notebook/fig_mae_vs_rate.png)

**Extended protocol:**
- Under MCAR at 20%, MICE with trees has the lowest imputation error (NRMSE 0.67 red,
  0.72 white), then MICE linear (0.76, 0.78) and kNN (0.80, 0.83); mean and median stay at
  about 1, and above 1 under MAR (biased).
- The rounded random forest regressor is the best classifier (MAE 0.408 red, 0.479 white
  without removed values; 0.444 and 0.510 at 20%; 0.472 and 0.546 at 40%).
- A Friedman test finds a difference between the imputers for every classifier on both
  wines (p < 0.05); MICE with trees has the best mean rank in 11 of 12 classifier–wine
  pairs. The gains are small: at 20% the imputers are closer than the fold-to-fold
  standard deviation.
- Gradient boosting on the incomplete data, without imputation, is the worst option
  (MAE 0.495 red, 0.550 white, averaged over the settings).

![Imputation error vs MAE](results/extended/fig_wine_imperr.png)

## Files in `src/`
| File | What it does |
|---|---|
| `run_with_group_notebook.py` | Wine with the function cells of the group notebook (section 1) |
| `logistic_at.py` | Re-implementation of `mord.LogisticAT` (all-threshold ordinal logistic regression) |
| `plot_group_notebook.py` | Summary and figures of the group-notebook runs |
| `make_missing.py` | Reads a table and removes values (MCAR/MAR/MNAR); saves the complete and incomplete files |
| `missingness.py` | Functions that remove values and measure the imputation error |
| `run_experiments.py` | Extended protocol: impute, classify, measure (section 2) |
| `ordinal_models.py` | Ordinal logistic regression (proportional odds) and rounded regression |
| `plot_results.py` | MAE and NRMSE against the missing rate (extended protocol) |
| `make_figures.py` | Figure and table of the report (extended protocol) |
| `friedman.py` | Friedman test over the imputers |
| `eda_wine.py` | Exploratory analysis (duplicates, classes, correlations, how predictable each feature is) |
| `remove_duplicates.py` | Saves copies of the wine files without duplicate rows |

Requirements: `pip install -r requirements.txt` (numpy, pandas, scipy, scikit-learn,
matplotlib, openpyxl). Tested with Python 3.13 and scikit-learn 1.9.

## Data source
P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis, *Wine Quality*, UCI Machine
Learning Repository, 2009, https://archive.ics.uci.edu/dataset/186/wine+quality
(CC BY 4.0).
