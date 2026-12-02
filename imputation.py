
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error, f1_score


def evaluate_imputation(
    X_train,
    X_test,
    y_train,
    y_test,
    numeric_columns,
    categorical_columns,
    method="mean",
    random_state=42
):
    """
    Impute missing values, train Random Forest
    and evaluate classification performance.

    Numerical features: mean or median.
    Categorical features: most frequent value.

    Returns classification results and imputed data.
    """

    if method not in ["mean", "median"]:
        raise ValueError("Method must be mean or median")

    # Numerical imputation
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=method))
    ])

    # Categorical imputation and encoding
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    transformers = []

    if numeric_columns:
        transformers.append(
            ("num", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers)

    # Classification pipeline
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=random_state
        ))
    ])

    # Fit only on training data
    model.fit(X_train, y_train)

    # Predict test labels
    y_pred = model.predict(X_test)

    # Classification metrics
    mae = mean_absolute_error(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    # ==========================================
    # RECOVER VALUES IN ORIGINAL COLUMNS
    # ==========================================

    X_recovered = X_test.copy()

    fitted_preprocessor = model.named_steps["preprocessing"]

    # Recover numerical features
    if numeric_columns:

        num_imputer = (
            fitted_preprocessor
            .named_transformers_["num"]
            .named_steps["imputer"]
        )

        recovered_num = num_imputer.transform(
            X_test[numeric_columns]
        )

        X_recovered[numeric_columns] = recovered_num

    # Recover categorical features
    if categorical_columns:

        cat_imputer = (
            fitted_preprocessor
            .named_transformers_["cat"]
            .named_steps["imputer"]
        )

        recovered_cat = cat_imputer.transform(
            X_test[categorical_columns]
        )

        X_recovered[categorical_columns] = recovered_cat

    return {
        "method": method,
        "MAE": mae,
        "Macro-F1": macro_f1,
        "X_recovered": X_recovered,
        "model": model
    }
