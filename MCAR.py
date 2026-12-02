
import numpy as np
import pandas as pd


def introduce_mcar(
    df: pd.DataFrame,
    missing_rate: float,
    columns=None,
    n_columns=None,
    random_state=None,
):
    """
    Introduce Missing Completely At Random (MCAR)
    values in a generic DataFrame of features.

    Existing missing values are preserved.
    Only observed values can be removed.

    Parameters
    ----------
    df : DataFrame
        Input features only (exclude the target).

    missing_rate : float
        Fraction of observed values to remove
        per selected column, between 0 and 1.

    columns : list, optional
        Columns where missing values are introduced.
        If None, columns are selected randomly.

    n_columns : int, optional
        Number of columns to select randomly.
        Default: approximately half.

    random_state : int, optional
        Random seed for reproducibility.

    Returns
    -------
    df_missing : DataFrame
        Dataset with artificial missing values.

    info : dict
        Information about missing values.

    missing_mask : DataFrame
        Boolean mask identifying removed values.
    """

    # 1. Validate missing rate
    if not 0 < missing_rate < 1:
        raise ValueError("missing_rate must be in (0, 1)")

    rng = np.random.default_rng(random_state)
    all_cols = list(df.columns)

    if not all_cols or not df.columns.is_unique:
        raise ValueError("Dataset must have unique feature columns.")

    # 2. Select columns
    if columns is None:
        if n_columns is None:
            n_columns = max(1, len(all_cols) // 2)

        if not 1 <= n_columns <= len(all_cols):
            raise ValueError("Invalid n_columns.")

        columns = list(
            rng.choice(
                all_cols,
                size=n_columns,
                replace=False
            )
        )
    else:
        columns = list(columns)

        if not columns or len(set(columns)) != len(columns):
            raise ValueError("Invalid columns.")

        if any(c not in all_cols for c in columns):
            raise ValueError("Unknown column.")

    # 3. Copy original dataset
    df_missing = df.copy()

    missing_mask = pd.DataFrame(
        False,
        index=df.index,
        columns=df.columns
    )

    info = {}

    # 4. Introduce MCAR
    for col in columns:

        # Find observed values
        observed_positions = np.flatnonzero(
            df[col].notna().to_numpy()
        )

        n_observed = len(observed_positions)

        # Calculate number of values to remove
        k = round(missing_rate * n_observed)

        # Randomly select observed positions
        selected = rng.choice(
            observed_positions,
            size=k,
            replace=False
        )

        col_index = df.columns.get_loc(col)

        # Replace selected values with NaN
        df_missing.iloc[selected, col_index] = np.nan

        # Record artificially removed positions
        missing_mask.iloc[selected, col_index] = True

        info[col] = {
            "original_missing": int(df[col].isna().sum()),
            "new_missing": int(k),
            "total_missing": int(df_missing[col].isna().sum())
        }

    return df_missing, info, missing_mask
