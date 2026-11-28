import pandas as pd
import numpy as np


def run_data_audit(df: pd.DataFrame, drop_threshold: float = 0.90) -> dict:
    """
    Performs initial data integrity audit:
    - Shape, data types, missingness, duplicates, and sparse columns (>90% missing).
    """
    total_rows = len(df)
    missing_counts = df.isna().sum()
    missing_percentages = (missing_counts / total_rows) * 100
    duplicate_count = df.duplicated().sum()

    sparse_columns = [
        col for col, pct in missing_percentages.items() if pct >= (drop_threshold * 100)
    ]

    print("=" * 60)
    print("STEP 1: INITIAL DATA AUDIT")
    print("=" * 60)
    print(f"Total Rows: {total_rows}, Total Columns: {df.shape[1]}")
    print(f"Duplicate Rows Detected: {duplicate_count}")
    print("\nMissing Values per Column:")
    for col in df.columns:
        print(f"  - {col}: {missing_counts[col]} ({missing_percentages[col]:.2f}%)")

    print(f"\nColumns with >= {int(drop_threshold * 100)}% Missingness (To Drop): {sparse_columns}")
    print("=" * 60)

    return {
        "total_rows": total_rows,
        "duplicate_count": duplicate_count,
        "missing_counts": missing_counts.to_dict(),
        "sparse_columns": sparse_columns,
    }
