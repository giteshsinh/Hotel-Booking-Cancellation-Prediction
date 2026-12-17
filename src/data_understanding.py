"""
data_understanding.py
---------------------
Hotel Booking Cancellation Classification Prediction
Milestone 1: Data Understanding Module

This script loads the raw hotel booking dataset and performs comprehensive
initial exploratory data checks:
- Dataset dimensions (rows and columns)
- Column names and data types
- Missing values (count and percentage)
- Duplicate record count
- Categorization into numerical and categorical features
- Target variable ('is_canceled') distribution
"""

import os
import pandas as pd


def load_dataset(filepath: str = "dataset/hotel_bookings.csv") -> pd.DataFrame:
    """Loads the dataset from the specified CSV path."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at path: {filepath}")
    
    print(f"[INFO] Loading dataset from: {filepath} ...")
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded successfully with shape: {df.shape[0]:,} rows and {df.shape[1]} columns.\n")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Performs initial data understanding and prints key statistics.
    Returns a dictionary summarizing the findings.
    """
    print("=" * 70)
    print("                 DATA UNDERSTANDING REPORT")
    print("=" * 70)

    # 1. Dimensions
    num_rows, num_cols = df.shape
    print(f"\n1. DATASET DIMENSIONS:")
    print(f"   - Total Rows   : {num_rows:,}")
    print(f"   - Total Columns: {num_cols}")

    # 2. Column Names & Data Types
    print(f"\n2. DATA TYPES BREAKDOWN:")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   - {str(dtype):<10}: {count} columns")

    # 3. Categorical vs Numerical Columns
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()

    print(f"\n3. FEATURE CATEGORIZATION:")
    print(f"   - Numerical Columns ({len(numerical_cols)}):")
    print(f"     {numerical_cols}")
    print(f"\n   - Categorical Columns ({len(categorical_cols)}):")
    print(f"     {categorical_cols}")

    # 4. Missing Values Analysis
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    print(f"\n4. MISSING VALUES ANALYSIS:")
    if len(missing_cols) == 0:
        print("   - No missing values found.")
    else:
        for col, count in missing_cols.items():
            pct = (count / num_rows) * 100
            print(f"   - {col:<12}: {count:>6,} missing ({pct:.2f}%)")

    # 5. Duplicate Records
    duplicates_count = df.duplicated().sum()
    duplicates_pct = (duplicates_count / num_rows) * 100
    print(f"\n5. DUPLICATE RECORDS:")
    print(f"   - Duplicated Rows: {duplicates_count:,} ({duplicates_pct:.2f}%)")

    # 6. Target Distribution ('is_canceled')
    target_col = "is_canceled"
    print(f"\n6. TARGET VARIABLE DISTRIBUTION ('{target_col}'):")
    target_counts = df[target_col].value_counts()
    target_pcts = df[target_col].value_counts(normalize=True) * 100

    print(f"   - 0 (Not Cancelled): {target_counts.get(0, 0):>6,} bookings ({target_pcts.get(0, 0):.2f}%)")
    print(f"   - 1 (Cancelled)    : {target_counts.get(1, 0):>6,} bookings ({target_pcts.get(1, 0):.2f}%)")
    print("=" * 70 + "\n")

    return {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "missing_values": missing_cols.to_dict(),
        "duplicate_count": duplicates_count,
        "target_distribution": {
            0: int(target_counts.get(0, 0)),
            1: int(target_counts.get(1, 0)),
        },
    }


if __name__ == "__main__":
    raw_df = load_dataset()
    summary = inspect_dataset(raw_df)
