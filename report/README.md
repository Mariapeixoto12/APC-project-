# Final report

*Impact of Data Imputation Techniques on Ordinal Classification* — Introduction to Machine
Learning, FEUP 2026/27. Two columns, at most 6 pages (plus references and the author
contributions).

- **`report.pdf`** — compiled version (draft: everything still missing is marked in red, `[TODO: ...]`).
- `report.tex` — LaTeX source; `refs.bib` — references.
- `figures/` — figures used in the report.
- `make_report_figures.py` — recreates Figure 2 and the rows of Table 2 from the results in
  the repository (`../results.csv`, `data/car_5seeds_from_notebook.csv`,
  `../wine_quality/results/group_notebook/results.csv`). The Wine figure and table of the
  extended protocol are made by `../wine_quality/src/make_figures.py`.

## Where the numbers come from
| Part of the report | Source |
|---|---|
| Table 2 (3 datasets, 20 %, seed 42) | `results.csv` of the group notebook |
| Car with 5 seeds (baseline, 10/20/40 %) | output of `imputation_ordinal_classification_mlp_clear.ipynb` |
| Wine Quality (all results) | `wine_quality/` |
| Mammographic Mass | `results.csv` of the group notebook (one seed) |

## How to compile
**Overleaf:** New project → Upload project → upload a zip of this folder → Recompile.

**Locally** (TeX Live or MiKTeX), from `report/`:
```
pdflatex report
bibtex report
pdflatex report
pdflatex report
```
To update the figures after new runs: `python make_report_figures.py` (needs numpy, pandas,
matplotlib), then paste the new `figures/tab_seed42.tex` rows into Table 2 of `report.tex`.

## Still to do (marked `[TODO]` in the PDF)
- Mammographic Mass with five seeds and at 10, 20 and 40 %, with a baseline without removed
  values; then update the abstract, Section 5 and the conclusion.
- Car Evaluation: MICE in the five-seed runs.
- Imputation error for Car Evaluation and Mammographic Mass.
- Decide whether BI-RADS is kept (the notebook keeps it, the first scripts leave it out).
- Confirm that the denoising autoencoder of the proposal is left out.
- Author contributions (CRediT): roles and percentages, adding up to 100 %.
