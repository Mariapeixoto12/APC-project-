
import random
import csv


def introduce_mcar(data, missing_rate, columns=None,
                   n_columns=None, random_state=None):
    """
    Introduce Missing Completely At Random (MCAR).

    data: list of rows, including only input features.
    missing_rate: fraction of observed values to remove.
    columns: column indices to modify.
    n_columns: number of columns to select randomly.
    random_state: random seed.

    Returns:
        data_missing, info, missing_mask
    """

    if not 0 < missing_rate < 1:
        raise ValueError("missing_rate must be between 0 and 1")

    rng = random.Random(random_state)

    if not data:
        raise ValueError("Dataset is empty")

    n_cols = len(data[0])

    if n_cols == 0 or any(len(row) != n_cols for row in data):
        raise ValueError("Invalid dataset dimensions")

    # Select columns
    if columns is None:
        if n_columns is None:
            n_columns = max(1, n_cols // 2)

        if not 1 <= n_columns <= n_cols:
            raise ValueError("Invalid n_columns")

        columns = rng.sample(range(n_cols), n_columns)

    else:
        columns = list(columns)

        if (not columns
                or len(set(columns)) != len(columns)
                or any(c not in range(n_cols) for c in columns)):
            raise ValueError("Invalid columns")

    # Preserve original data
    data_missing = [row.copy() for row in data]

    missing_mask = [
        [False] * n_cols for _ in data
    ]

    info = {}

    for col in columns:

        # Only existing values can be removed
        observed = [
            i for i, row in enumerate(data)
            if row[col] not in ("?", "", None)
        ]

        n_observed = len(observed)
        k = round(missing_rate * n_observed)

        # Randomly select cells
        selected = rng.sample(observed, k)

        for i in selected:
            data_missing[i][col] = "?"
            missing_mask[i][col] = True

        info[col] = {
            "original_missing": len(data) - n_observed,
            "new_missing": k,
            "total_missing": len(data) - n_observed + k
        }

    return data_missing, info, missing_mask
