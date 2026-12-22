
"""Load and validate train/test datasets for model development."""

from pathlib import Path
import json

import pandas as pd


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "data" / "processed"

ORIGINAL_FILE = PROCESSED_DIR / "credit_default_cleaned.csv"
FEATURE_FILE = PROCESSED_DIR / "credit_default_features.csv"
SPLIT_FILE = PROCESSED_DIR / "split_indices.csv"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

PREPARATION_REPORT = REPORT_DIR / "data_preparation_report.json"

TARGET = "default.payment.next.month"

EXPECTED_TRAIN_ROWS = 24000
EXPECTED_TEST_ROWS = 6000


# =========================================================
# 2. LOAD DATASETS
# =========================================================

def load_datasets():
    """Load original, engineered and split datasets."""

    required_files = [
        ORIGINAL_FILE,
        FEATURE_FILE,
        SPLIT_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    original_df = pd.read_csv(ORIGINAL_FILE)
    engineered_df = pd.read_csv(FEATURE_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    return original_df, engineered_df, split_df


# =========================================================
# 3. VALIDATE DATASETS
# =========================================================

def validate_datasets(
    original_df,
    engineered_df,
    split_df,
):
    """Validate row alignment, target and split integrity."""

    if len(original_df) != len(engineered_df):
        raise ValueError(
            "Original and engineered dataset row counts differ."
        )

    if len(original_df) != len(split_df):
        raise ValueError(
            "Dataset and split index row counts differ."
        )

    if TARGET not in original_df.columns:
        raise ValueError("Target missing from original dataset.")

    if TARGET not in engineered_df.columns:
        raise ValueError("Target missing from engineered dataset.")

    if TARGET not in split_df.columns:
        raise ValueError("Target missing from split file.")

    if not original_df[TARGET].equals(engineered_df[TARGET]):
        raise ValueError(
            "Target mismatch between original and engineered datasets."
        )

    if not original_df[TARGET].equals(split_df[TARGET]):
        raise ValueError(
            "Target mismatch between dataset and split file."
        )

    original_features = [
        col for col in original_df.columns if col != TARGET
    ]

    if not original_df[original_features].equals(
        engineered_df[original_features]
    ):
        raise ValueError(
            "Original feature values or row order differ."
        )

    expected_indices = list(range(len(original_df)))

    if split_df["row_index"].tolist() != expected_indices:
        raise ValueError(
            "Split row indices do not match dataset row order."
        )

    if split_df["split"].isnull().any():
        raise ValueError("Missing split assignments detected.")

    if set(split_df["split"].unique()) != {"train", "test"}:
        raise ValueError(
            "Split file must contain only train and test assignments."
        )

    if split_df["group_id"].isnull().any():
        raise ValueError("Missing group IDs detected.")

    train_groups = set(
        split_df.loc[
            split_df["split"] == "train", "group_id"
        ]
    )

    test_groups = set(
        split_df.loc[
            split_df["split"] == "test", "group_id"
        ]
    )

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            "Duplicate-profile group leakage detected."
        )

    train_count = int(
        (split_df["split"] == "train").sum()
    )

    test_count = int(
        (split_df["split"] == "test").sum()
    )

    if train_count != EXPECTED_TRAIN_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_ROWS} training rows, "
            f"found {train_count}."
        )

    if test_count != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_ROWS} testing rows, "
            f"found {test_count}."
        )

    return train_count, test_count, len(overlap)


# =========================================================
# 4. PREPARE ORIGINAL AND ENGINEERED DATASETS
# =========================================================

def prepare_datasets(
    original_df,
    engineered_df,
    split_df,
):
    """Create train/test datasets for both feature configurations."""

    train_mask = split_df["split"].eq("train").to_numpy()
    test_mask = split_df["split"].eq("test").to_numpy()

    y = original_df[TARGET].copy()

    X_original = original_df.drop(columns=[TARGET]).copy()

    X_engineered = engineered_df.drop(columns=[TARGET]).copy()

    datasets = {
        "original": {
            "X_train": X_original.loc[train_mask].reset_index(drop=True),
            "X_test": X_original.loc[test_mask].reset_index(drop=True),
            "y_train": y.loc[train_mask].reset_index(drop=True),
            "y_test": y.loc[test_mask].reset_index(drop=True),
        },
        "engineered": {
            "X_train": X_engineered.loc[train_mask].reset_index(drop=True),
            "X_test": X_engineered.loc[test_mask].reset_index(drop=True),
            "y_train": y.loc[train_mask].reset_index(drop=True),
            "y_test": y.loc[test_mask].reset_index(drop=True),
        },
    }

    return datasets


# =========================================================
# 5. GENERATE PREPARATION REPORT
# =========================================================

def generate_report(
    original_df,
    engineered_df,
    split_df,
    train_count,
    test_count,
    group_overlap,
):
    """Save data preparation and validation statistics."""

    train_target = split_df.loc[
        split_df["split"] == "train", TARGET
    ]

    test_target = split_df.loc[
        split_df["split"] == "test", TARGET
    ]

    report = {
        "dataset_rows": int(len(original_df)),
        "original_feature_count": int(
            original_df.shape[1] - 1
        ),
        "engineered_feature_count": int(
            engineered_df.shape[1] - 1
        ),
        "training_rows": train_count,
        "testing_rows": test_count,
        "training_default_rate": round(
            float(train_target.mean()), 4
        ),
        "testing_default_rate": round(
            float(test_target.mean()), 4
        ),
        "training_class_distribution": {
            str(k): int(v)
            for k, v in train_target.value_counts()
            .sort_index()
            .items()
        },
        "testing_class_distribution": {
            str(k): int(v)
            for k, v in test_target.value_counts()
            .sort_index()
            .items()
        },
        "group_overlap": int(group_overlap),
        "group_leakage_check_passed": group_overlap == 0,
        "original_missing_values": int(
            original_df.isnull().sum().sum()
        ),
        "engineered_missing_values": int(
            engineered_df.isnull().sum().sum()
        ),
        "engineered_ratio_missing_values": int(
            engineered_df["PAYMENT_TO_BILL_RATIO"].isnull().sum()
        ),
        "preparation_status": "passed",
    }

    PREPARATION_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report


# =========================================================
# 6. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading datasets...")

    original_df, engineered_df, split_df = load_datasets()

    print("All datasets loaded successfully.")

    print("\nValidating datasets...")

    train_count, test_count, group_overlap = validate_datasets(
        original_df,
        engineered_df,
        split_df,
    )

    print("Dataset validation passed.")

    print("\nPreparing original and engineered datasets...")

    datasets = prepare_datasets(
        original_df,
        engineered_df,
        split_df,
    )

    print("Model datasets prepared successfully.")

    report = generate_report(
        original_df,
        engineered_df,
        split_df,
        train_count,
        test_count,
        group_overlap,
    )

    print("\nORIGINAL DATASET")
    print("Training shape:", datasets["original"]["X_train"].shape)
    print("Testing shape:", datasets["original"]["X_test"].shape)

    print("\nENGINEERED DATASET")
    print("Training shape:", datasets["engineered"]["X_train"].shape)
    print("Testing shape:", datasets["engineered"]["X_test"].shape)

    print("\nVALIDATION SUMMARY")
    print("Training rows:", train_count)
    print("Testing rows:", test_count)
    print("Group overlap:", group_overlap)
    print(
        "Group leakage check:",
        report["group_leakage_check_passed"],
    )

    print("\nMissing values:")
    print(
        "Original training:",
        int(datasets["original"]["X_train"].isnull().sum().sum()),
    )
    print(
        "Engineered training:",
        int(datasets["engineered"]["X_train"].isnull().sum().sum()),
    )

    print("\nPreparation report saved:")
    print(PREPARATION_REPORT)

    return datasets


if __name__ == "__main__":
    main()
