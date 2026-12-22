
"""Validated and reproducible preprocessing for the UCI credit default dataset."""

from pathlib import Path
import json

import pandas as pd


# ---------------------------------------------------------
# 1. Project paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "credit_default_cleaned.csv"
REPORT_FILE = PROCESSED_DIR / "data_quality_report.json"

TARGET = "default.payment.next.month"


# ---------------------------------------------------------
# 2. Original column names and their documented meanings
# ---------------------------------------------------------

COLUMN_RENAME = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
}

REPAYMENT_COLUMNS = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

BILL_COLUMNS = [
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
]

EXPECTED_COLUMNS = list(COLUMN_RENAME) + [TARGET]


# ---------------------------------------------------------
# 3. Main preprocessing function
# ---------------------------------------------------------

def inspect_and_prepare() -> pd.DataFrame:
    """Validate, rename and save the UCI credit default dataset."""

    # Check whether the raw dataset exists.
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_FILE}"
        )

    # Load the original dataset.
    df = pd.read_csv(RAW_FILE)

    # Validate the dataset schema.
    missing_columns = sorted(
        set(EXPECTED_COLUMNS) - set(df.columns)
    )

    unexpected_columns = sorted(
        set(df.columns) - set(EXPECTED_COLUMNS)
    )

    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Schema mismatch. "
            f"Missing columns: {missing_columns}; "
            f"Unexpected columns: {unexpected_columns}"
        )

    # Check for missing values.
    if df.isna().any().any():
        raise ValueError(
            "Missing values detected in the raw dataset."
        )

    # Validate target values.
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    # Rename original feature columns.
    df = df.rename(columns=COLUMN_RENAME)

    # -----------------------------------------------------
    # 4. Categorical code investigation
    # -----------------------------------------------------

    undocumented_sex = sorted(
        set(df["SEX"].unique()) - {1, 2}
    )

    undocumented_education = sorted(
        set(df["EDUCATION"].unique()) - {1, 2, 3, 4}
    )

    undocumented_marriage = sorted(
        set(df["MARRIAGE"].unique()) - {1, 2, 3}
    )

    # -----------------------------------------------------
    # 5. Repayment status validation
    # -----------------------------------------------------

    valid_repayment_codes = set(range(-2, 9))

    invalid_repayment = {
        col: sorted(
            set(df[col].unique()) - valid_repayment_codes
        )
        for col in REPAYMENT_COLUMNS
    }

    # -----------------------------------------------------
    # 6. Duplicate record investigation
    # -----------------------------------------------------

    feature_columns = [
        col for col in df.columns if col != TARGET
    ]

    duplicate_complete_rows = int(
        df.duplicated().sum()
    )

    duplicate_feature_rows = int(
        df[feature_columns].duplicated().sum()
    )

    grouped_targets = (
        df.groupby(feature_columns, dropna=False)[TARGET]
        .nunique()
    )

    conflicting_groups = int(
        (grouped_targets > 1).sum()
    )

    conflicting_records = int(
        df.groupby(feature_columns, dropna=False)[TARGET]
        .transform("nunique")
        .gt(1)
        .sum()
    )

    # -----------------------------------------------------
    # 7. Negative bill amount investigation
    # -----------------------------------------------------

    negative_bill_counts = {
        col: int((df[col] < 0).sum())
        for col in BILL_COLUMNS
    }

    # -----------------------------------------------------
    # 8. Generate data quality report
    # -----------------------------------------------------

    report = {
        "dataset": "UCI Default of Credit Card Clients",

        "prepared_shape": [
            int(df.shape[0]),
            int(df.shape[1]),
        ],

        "missing_values": {
            col: int(count)
            for col, count in df.isna().sum().items()
        },

        "duplicate_complete_rows": duplicate_complete_rows,

        "duplicate_feature_rows": duplicate_feature_rows,

        "conflicting_duplicate_groups": conflicting_groups,

        "records_in_conflicting_groups": conflicting_records,

        "target_distribution": {
            str(k): int(v)
            for k, v in (
                df[TARGET].value_counts().sort_index().items()
            )
        },

        "categorical_code_investigation": {
            "SEX": {
                "undocumented_codes": undocumented_sex
            },
            "EDUCATION": {
                "undocumented_codes": undocumented_education
            },
            "MARRIAGE": {
                "undocumented_codes": undocumented_marriage
            },
        },

        "repayment_code_validation": {
            col: {
                "minimum": int(df[col].min()),
                "maximum": int(df[col].max()),
                "invalid_codes": invalid_repayment[col],
            }
            for col in REPAYMENT_COLUMNS
        },

        "negative_bill_amount_counts": negative_bill_counts,

        "preprocessing_decisions": [
            "Renamed 23 feature columns using documented UCI definitions.",
            "Preserved the original target column name.",
            "Preserved all original records.",
            "Did not remove duplicate records.",
            "Preserved negative bill amounts.",
            "Preserved undocumented categorical values for investigation.",
            "Did not apply scaling, imputation or resampling.",
        ],
    }

    # -----------------------------------------------------
    # 9. Save processed dataset and quality report
    # -----------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            default=int,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # 10. Display preprocessing summary
    # -----------------------------------------------------

    print("\nPreprocessing completed successfully.")

    print(f"\nPrepared dataset: {OUTPUT_FILE}")
    print(f"Quality report: {REPORT_FILE}")

    print(f"\nDataset shape: {df.shape}")

    print(
        f"Duplicate complete rows: "
        f"{duplicate_complete_rows}"
    )

    print(
        f"Duplicate feature rows: "
        f"{duplicate_feature_rows}"
    )

    print(
        f"Conflicting duplicate groups: "
        f"{conflicting_groups}"
    )

    print(
        f"Records in conflicting groups: "
        f"{conflicting_records}"
    )

    print("\nTarget distribution:")

    print(
        df[TARGET]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df


# ---------------------------------------------------------
# 11. Execute preprocessing
# ---------------------------------------------------------

if __name__ == "__main__":
    inspect_and_prepare()
