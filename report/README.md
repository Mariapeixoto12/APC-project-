# Final report

*Impact of Data Imputation Techniques on Ordinal Classification* — Introduction to Machine
Learning, FEUP 2026/27. Two columns, at most 6 pages (plus references and the author
contributions).

- **`report.pdf`** — compiled version.
- `report.tex` — LaTeX source; `refs.bib` — references.
- `figures/` — figures used in the report.
- `make_report_figures.py` — recreates Figure 2 and the rows of Tables 2 and 3 from the results in
  the repository (`../final_version/imputation_5seeds_results.xlsx`,
  `../wine_quality/results/group_notebook/results.csv`). The Wine figure and table of the
  extended protocol are made by `../wine_quality/src/make_figures.py`.

## Where the numbers come from
| Part of the report | Source |
|---|---|
| Car Evaluation (all results) | `final_version/imputation_5seeds_results.xlsx` |
| Wine Quality (all results) | `wine_quality/` |
| Mammographic Mass (all results) | `final_version/imputation_5seeds_results.xlsx` |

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
openpyxl, matplotlib), then paste the rows of `figures/tab_mae20.tex` and `figures/tab_f1.tex` into Tables 2
and 3 of `report.tex`.

## If the Excel file changes
Run `make_report_figures.py` again, paste the table rows, and update the Mammographic Mass numbers in
Section 5 (and the sentences about BI-RADS = 55, if it is corrected).
