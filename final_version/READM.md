# Final Version

This folder contains the final implementation and experimental results of the imputation and ordinal classification project.

## Files

- **imputation_ordinal_classification_final.ipynb** - Complete experimental pipeline, including dataset preprocessing, MCAR/MAR missingness, Mean/KNN/MICE imputation, classification, evaluation and validation.
- **imputation_5seeds_results.xlsx** - Experimental results across five random seeds and three missingness rates (10%, 20% and 40%).

## Excel Structure

- **All_results** - Individual classification results for all experimental configurations.
- **Five_seed_summary** - Mean and standard deviation of classification metrics across five seeds.
- **Car Evaluation / Wine Quality / Mammographic Mass** - Dataset-specific results.
- **Baseline** - Classification results without artificially introduced missing values.
- **Imputation_NRMSE** - Individual imputation reconstruction errors.
- **NRMSE_summary** - Mean and standard deviation of imputation errors.

## Evaluation Metrics

- **Classification:** MAE, QWK, Accuracy and Macro-F1.
- **Imputation:** NRMSE.

