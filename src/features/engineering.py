
"""Feature engineering for the UCI credit default prediction project."""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "credit_default_cleaned.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "credit_default_features.csv"
)

TARGET = "default.payment.next.month"

REPAYMENT_COLUMNS = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
]

BILL_COLUMNS = [
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
]

PAYMENT_COLUMNS = [
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


# =========================================================
# 2. FEATURE ENGINEERING
# =========================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial and repayment behaviour features."""

    required_columns = (
        ["LIMIT_BAL"]
        + REPAYMENT_COLUMNS
        + BILL_COLUMNS
        + PAYMENT_COLUMNS
    )

    missing_columns = sorted(
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing values detected in required feature columns."
        )

    result = df.copy()

    # -----------------------------------------------------
    # A. REPAYMENT BEHAVIOUR FEATURES
    # -----------------------------------------------------

    result["DELAYED_PAYMENT_MONTHS"] = (
        result[REPAYMENT_COLUMNS] > 0
    ).sum(axis=1)

    result["MAX_REPAYMENT_DELAY"] = (
        result[REPAYMENT_COLUMNS]
        .clip(lower=0)
        .max(axis=1)
    )

    result["AVG_REPAYMENT_DELAY"] = (
        result[REPAYMENT_COLUMNS]
        .clip(lower=0)
        .mean(axis=1)
    )

    result["TOTAL_REPAYMENT_DELAY"] = (
        result[REPAYMENT_COLUMNS]
        .clip(lower=0)
        .sum(axis=1)
    )

    result["RECENT_DELAY_CHANGE"] = (
        result["PAY_0"] - result["PAY_6"]
    )

    # -----------------------------------------------------
    # B. BILL AMOUNT FEATURES
    # -----------------------------------------------------

    result["TOTAL_BILL_AMOUNT"] = (
        result[BILL_COLUMNS].sum(axis=1)
    )

    result["AVERAGE_BILL_AMOUNT"] = (
        result[BILL_COLUMNS].mean(axis=1)
    )

    result["MAX_BILL_AMOUNT"] = (
        result[BILL_COLUMNS].max(axis=1)
    )

    result["MIN_BILL_AMOUNT"] = (
        result[BILL_COLUMNS].min(axis=1)
    )

    result["BILL_AMOUNT_CHANGE"] = (
        result["BILL_AMT1"] - result["BILL_AMT6"]
    )

    # -----------------------------------------------------
    # C. PAYMENT AMOUNT FEATURES
    # -----------------------------------------------------

    result["TOTAL_PAYMENT_AMOUNT"] = (
        result[PAYMENT_COLUMNS].sum(axis=1)
    )

    result["AVERAGE_PAYMENT_AMOUNT"] = (
        result[PAYMENT_COLUMNS].mean(axis=1)
    )

    result["MAX_PAYMENT_AMOUNT"] = (
        result[PAYMENT_COLUMNS].max(axis=1)
    )

    result["MIN_PAYMENT_AMOUNT"] = (
        result[PAYMENT_COLUMNS].min(axis=1)
    )

    result["PAYMENT_AMOUNT_CHANGE"] = (
        result["PAY_AMT1"] - result["PAY_AMT6"]
    )

    # -----------------------------------------------------
    # D. CREDIT UTILIZATION FEATURES
    # -----------------------------------------------------

    result["LATEST_CREDIT_UTILIZATION"] = (
        result["BILL_AMT1"]
        / result["LIMIT_BAL"].replace(0, np.nan)
    )

    result["AVERAGE_CREDIT_UTILIZATION"] = (
        result["AVERAGE_BILL_AMOUNT"]
        / result["LIMIT_BAL"].replace(0, np.nan)
    )

    # -----------------------------------------------------
    # E. PAYMENT-TO-BILL RATIO
    # -----------------------------------------------------

    # Only positive bill amounts contribute to the denominator.
    # Original bill values remain unchanged.

    positive_bill_total = (
        result[BILL_COLUMNS]
        .clip(lower=0)
        .sum(axis=1)
    )

    # Identify customers with zero positive bill total.
    result["ZERO_POSITIVE_BILL_TOTAL"] = (
        positive_bill_total == 0
    ).astype(int)

    # Undefined ratios remain NaN for later imputation.
    result["PAYMENT_TO_BILL_RATIO"] = (
        result["TOTAL_PAYMENT_AMOUNT"]
        / positive_bill_total.replace(0, np.nan)
    )

    # -----------------------------------------------------
    # F. VALIDATION
    # -----------------------------------------------------

    if len(result) != len(df):
        raise AssertionError(
            "Feature engineering changed the row count."
        )

    if not result.index.equals(df.index):
        raise AssertionError(
            "Feature engineering changed the row order."
        )

    if TARGET in df.columns:
        if not result[TARGET].equals(df[TARGET]):
            raise AssertionError(
                "Target column was modified."
            )

    indicator_values = set(
        result["ZERO_POSITIVE_BILL_TOTAL"].unique()
    )

    if not indicator_values.issubset({0, 1}):
        raise AssertionError(
            "Zero positive bill indicator must be binary."
        )

    numeric_values = result.select_dtypes(
        include=np.number
    ).to_numpy(dtype=float)

    if np.isinf(numeric_values).any():
        raise AssertionError(
            "Infinite numerical values detected."
        )

    return result


# =========================================================
# 3. EXECUTION AND OUTPUT
# =========================================================

def run_feature_engineering() -> pd.DataFrame:
    """Load, engineer, validate and save the dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)
    original_columns = len(df.columns)

    engineered_df = create_features(df)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    engineered_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    new_features = [
        column
        for column in engineered_df.columns
        if column not in df.columns
    ]

    print("\nFeature engineering completed successfully.")

    print(f"\nInput file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")

    print(f"\nOriginal rows: {original_rows}")
    print(f"Original columns: {original_columns}")

    print(f"Final rows: {len(engineered_df)}")
    print(f"Final columns: {len(engineered_df.columns)}")

    print(f"\nNew features created: {len(new_features)}")

    print("\nNew feature names:")

    for feature in new_features:
        print(f"- {feature}")

    print("\nMissing values in new features:")

    print(
        engineered_df[new_features]
        .isna()
        .sum()
        .to_string()
    )

    print("\nZero positive bill total distribution:")

    print(
        engineered_df["ZERO_POSITIVE_BILL_TOTAL"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nFinal dataset shape:", engineered_df.shape)

    return engineered_df


# =========================================================
# 4. MAIN
# =========================================================

if __name__ == "__main__":
    run_feature_engineering()
