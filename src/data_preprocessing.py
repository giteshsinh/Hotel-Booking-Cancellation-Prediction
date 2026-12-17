"""
data_preprocessing.py
---------------------
Hotel Booking Cancellation Classification Prediction
Milestone 1: Data Cleaning, Preprocessing & Basic Feature Engineering Module

This module performs:
1. Handling invalid records (zero guests, negative ADR)
2. Handling missing values (imputation with domain rationale)
3. Addressing duplicate records
4. Removing target leakage and uninformative columns with documented justification
5. Engineering core domain features:
   - total_stay_nights
   - total_guests
   - previous_booking_activity
6. Exporting the cleaned dataset ready for Phase 2 model training
"""

import os
import pandas as pd


def handle_invalid_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies and removes obvious invalid rows:
    - 0 guests (adults == 0 and children == 0 and babies == 0)
    - Negative average daily rate (adr < 0)
    """
    initial_rows = len(df)

    # 1. Zero guest bookings
    zero_guests_mask = (df["adults"] == 0) & (df["children"] == 0) & (df["babies"] == 0)
    num_zero_guests = zero_guests_mask.sum()

    # 2. Negative ADR
    negative_adr_mask = df["adr"] < 0
    num_negative_adr = negative_adr_mask.sum()

    print("\n--- 1. INVALID RECORDS HANDLING ---")
    print(f"Initial row count: {initial_rows:,}")
    print(f"Found {num_zero_guests} records with 0 guests (adults=0, children=0, babies=0).")
    print(f"Found {num_negative_adr} records with negative ADR (adr < 0).")

    # Filter out invalid records
    cleaned_df = df[~zero_guests_mask & ~negative_adr_mask].copy()
    print(f"Removed {num_zero_guests + num_negative_adr} invalid records. Remaining: {len(cleaned_df):,}")
    return cleaned_df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values with domain justification:
    - 'children': 4 missing values -> Impute with 0 (median/mode)
    - 'country': 488 missing values -> Impute with 'Unknown'
    - 'agent': 16,340 missing values -> Impute with 0 (represents direct booking with no agent)
    - 'company': 112,593 missing values (94.3%) -> Dropped due to extreme sparsity
    """
    df = df.copy()
    print("\n--- 2. MISSING VALUE HANDLING ---")

    # Impute 'children' with 0
    df["children"] = df["children"].fillna(0).astype(int)
    print("Imputed 'children' (missing=4) with 0.")

    # Impute 'country' with 'Unknown'
    df["country"] = df["country"].fillna("Unknown")
    print("Imputed 'country' (missing=488) with 'Unknown'.")

    # Impute 'agent' with 0
    df["agent"] = df["agent"].fillna(0).astype(int)
    print("Imputed 'agent' (missing=16,340) with 0 (indicating No Agent / Direct Booking).")

    # Drop 'company' column
    df = df.drop(columns=["company"])
    print("Dropped column 'company': Over 94% missing values (112,593 rows); uninformative.")

    return df


def remove_leakage_and_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes columns that introduce target leakage or are post-outcome records:
    - 'reservation_status': Indicates final outcome ('Check-Out', 'Canceled', 'No-Show').
      Using this in training would cause 100% target leakage.
    - 'reservation_status_date': Date the status was recorded; recorded post-outcome.
    """
    df = df.copy()
    print("\n--- 3. TARGET LEAKAGE & IRRELEVANT COLUMNS REMOVAL ---")

    leakage_cols = ["reservation_status", "reservation_status_date"]
    for col in leakage_cols:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"Dropped target leakage column: '{col}' (records post-booking outcome).")

    return df


def handle_duplicates(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Analyzes duplicate records.
    If drop_duplicates is True, removes identical rows to prevent train-test data leakage.
    """
    initial_rows = len(df)
    duplicates_count = df.duplicated().sum()

    print("\n--- 4. DUPLICATE RECORDS HANDLING ---")
    print(f"Found {duplicates_count:,} duplicate rows ({duplicates_count / initial_rows * 100:.2f}%).")

    if drop_duplicates:
        df = df.drop_duplicates().copy()
        print(f"Removed duplicates. Remaining unique records: {len(df):,}")
    else:
        print("Duplicates retained as per configuration.")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates intuitive, domain-specific features without overcomplication:
    1. total_stay_nights: stays_in_weekend_nights + stays_in_week_nights
    2. total_guests: adults + children + babies
    3. previous_booking_activity: 1 if previous_cancellations + previous_bookings_not_canceled > 0, else 0
    """
    df = df.copy()
    print("\n--- 5. FEATURE ENGINEERING ---")

    # 1. Total stay nights
    df["total_stay_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    print("Created feature: 'total_stay_nights' (stays_in_weekend_nights + stays_in_week_nights).")

    # 2. Total guests
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    print("Created feature: 'total_guests' (adults + children + babies).")

    # 3. Previous booking activity (Indicator of past customer interaction)
    df["previous_booking_activity"] = (
        (df["previous_cancellations"] + df["previous_bookings_not_canceled"]) > 0
    ).astype(int)
    print("Created feature: 'previous_booking_activity' (1 if guest had prior bookings, else 0).")

    return df


def preprocess_pipeline(
    raw_filepath: str = "dataset/hotel_bookings.csv",
    output_filepath: str = "dataset/cleaned_hotel_bookings.csv",
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Executes the end-to-end data cleaning and preprocessing pipeline.
    """
    print("=" * 70)
    print("                 DATA PREPROCESSING PIPELINE")
    print("=" * 70)

    # Load raw data
    raw_df = pd.read_csv(raw_filepath)
    print(f"Loaded raw data: {raw_df.shape[0]:,} rows, {raw_df.shape[1]} columns.")

    # 1. Invalid records
    df_clean = handle_invalid_records(raw_df)

    # 2. Missing values
    df_clean = handle_missing_values(df_clean)

    # 3. Target leakage removal
    df_clean = remove_leakage_and_irrelevant_columns(df_clean)

    # 4. Basic feature engineering
    df_clean = engineer_features(df_clean)

    # 5. Duplicates removal
    df_clean = handle_duplicates(df_clean, drop_duplicates=drop_duplicates)

    # Export cleaned dataset
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    df_clean.to_csv(output_filepath, index=False)
    print(f"\n[SUCCESS] Cleaned dataset saved to: {output_filepath}")
    print(f"Final Cleaned Dataset Dimensions: {df_clean.shape[0]:,} rows, {df_clean.shape[1]} columns.")
    print("=" * 70 + "\n")

    return df_clean


if __name__ == "__main__":
    cleaned_df = preprocess_pipeline()
