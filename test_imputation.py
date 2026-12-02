
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from MCAR import introduce_mcar
from imputation import evaluate_imputation


ROOT = Path(__file__).resolve().parent


# ==========================================
# LOAD DATASETS
# ==========================================

def find_dataset(folder, filename):
    for path in [
        ROOT / folder / filename,
        ROOT / filename
    ]:
        if path.exists():
            return path

    raise FileNotFoundError(filename)


def load_dataset(name):

    if name == "mammographic":

        columns = [
            "BI-RADS", "Age", "Shape",
            "Margin", "Density", "Severity"
        ]

        df = pd.read_csv(
            find_dataset(
                "mammographic+mass",
                "mammographic_masses.data"
            ),
            header=None,
            names=columns,
            na_values="?"
        )

        # Exclude BI-RADS and target
        X = df.drop(columns=["BI-RADS", "Severity"])
        y = df["Severity"]

        numeric = ["Age"]
        categorical = ["Shape", "Margin", "Density"]

    elif name == "car":

        columns = [
            "buying", "maint", "doors",
            "persons", "lug_boot", "safety",
            "class"
        ]

        df = pd.read_csv(
            find_dataset("car+evaluation", "car.data"),
            header=None,
            names=columns
        )

        X = df.drop(columns=["class"])

        class_order = {
            "unacc": 0,
            "acc": 1,
            "good": 2,
            "vgood": 3
        }

        y = df["class"].map(class_order)

        numeric = []
        categorical = list(X.columns)

    else:
        raise ValueError("Unknown dataset")

    return X, y, numeric, categorical


# ==========================================
# RUN EXPERIMENT
# ==========================================

def run_experiment(dataset_name):

    print("\n====================================")
    print("DATASET:", dataset_name.upper())
    print("====================================")

    X, y, numeric, categorical = load_dataset(dataset_name)

    # Split before masking or imputing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Generate artificial missing values
    X_train_missing, _, train_mask = introduce_mcar(
        X_train,
        missing_rate=0.20,
        columns=list(X.columns),
        random_state=42
    )

    X_test_missing, _, test_mask = introduce_mcar(
        X_test,
        missing_rate=0.20,
        columns=list(X.columns),
        random_state=43
    )

    print("\n=== ARTIFICIAL MISSING VALUES ===")
    print("Train:")
    print(train_mask.sum())
    print("Test:")
    print(test_mask.sum())

    results = []

    # Evaluate mean and median
    for method in ["mean", "median"]:

        result = evaluate_imputation(
            X_train_missing,
            X_test_missing,
            y_train,
            y_test,
            numeric_columns=numeric,
            categorical_columns=categorical,
            method=method
        )

        X_recovered = result["X_recovered"]

        # Compare artificially removed values
        comparisons = []

        for col in X.columns:

            removed_rows = test_mask.index[
                test_mask[col]
            ]

            for idx in removed_rows:

                comparisons.append({
                    "Row": idx,
                    "Feature": col,
                    "Original": X_test.loc[idx, col],
                    "After MCAR": X_test_missing.loc[idx, col],
                    "Recovered": X_recovered.loc[idx, col]
                })

        comparison_df = pd.DataFrame(comparisons)

        print(f"\n=== {method.upper()} IMPUTATION ===")

        print("\nRecovered values:")
        print(comparison_df.head(20).to_string(index=False))

        print("\nClassification performance:")
        print("MAE:", round(result["MAE"], 4))
        print("Macro-F1:", round(result["Macro-F1"], 4))

        # Save comparison
        comparison_df.to_csv(
            ROOT / f"{dataset_name}_{method}_recovery.csv",
            index=False
        )

        results.append({
            "Dataset": dataset_name,
            "Method": method,
            "MAE": result["MAE"],
            "Macro-F1": result["Macro-F1"]
        })

    return results


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    results = []

    for dataset in ["mammographic", "car"]:
        results.extend(run_experiment(dataset))

    results_df = pd.DataFrame(results)

    print("\n=== FINAL RESULTS ===")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        ROOT / "imputation_results.csv",
        index=False
    )
