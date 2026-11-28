import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from .config import (
    NUMERIC_FEATURE_COLS,
    CATEGORICAL_COLUMNS,
    MISSINGNESS_DROP_THRESHOLD,
    SEPAL_LENGTH_BOUNDS,
    SEPAL_WIDTH_BOUNDS,
    PETAL_LENGTH_BOUNDS,
    PETAL_WIDTH_BOUNDS,
)


def clean_dirty_iris(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes and sanitizes dirty Iris data:
    1. Removes duplicate rows.
    2. Drops columns with >= 90% missingness (e.g., collector_notes, soil_ph_test).
    3. Standardizes categorical formatting (e.g., collection_site).
    4. Coerces non-numeric strings ('not measured') to NaN.
    5. Flags and converts invalid values (negatives, implausible values like 25.0) to NaN.
    6. Imputes missing numeric values using robust median imputation.
    """
    df = df_raw.copy()

    # 1. Deduplication
    initial_len = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Cleaner] Deduplicated: {initial_len - len(df)} duplicate rows removed.")

    # 2. Drop high missingness columns (> 90%)
    missing_pct = df.isna().mean()
    drop_cols = missing_pct[missing_pct >= MISSINGNESS_DROP_THRESHOLD].index.tolist()
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"[Cleaner] Dropped sparse columns (>90% missing): {drop_cols}")

    # 3. Standardize categorical text
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({"Nan": np.nan, "": np.nan})

    # 4. Coerce numeric columns to float (handles 'not measured', etc.)
    for col in NUMERIC_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Sanitize domain bounds (set invalid/negative values to NaN)
    bounds_map = {
        "sepal_length_cm": SEPAL_LENGTH_BOUNDS,
        "sepal_width_cm": SEPAL_WIDTH_BOUNDS,
        "petal_length_cm": PETAL_LENGTH_BOUNDS,
        "petal_width_cm": PETAL_WIDTH_BOUNDS,
    }

    for col, (low, high) in bounds_map.items():
        if col in df.columns:
            invalid_mask = (df[col] < low) | (df[col] > high)
            invalid_count = invalid_mask.sum()
            if invalid_count > 0:
                print(f"[Cleaner] Replaced {invalid_count} out-of-bounds values in '{col}' with NaN.")
                df.loc[invalid_mask, col] = np.nan

    # 6. Impute missing values in numeric features using median
    imputer = SimpleImputer(strategy="median")
    df[NUMERIC_FEATURE_COLS] = imputer.fit_transform(df[NUMERIC_FEATURE_COLS])
    print("[Cleaner] Completed median imputation on measurement features.")

    return df
