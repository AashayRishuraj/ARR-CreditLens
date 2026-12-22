
"""Leakage-aware, group-stratified train/test splitting."""

from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_PROCESSED_FILE = (
    ROOT / "data" / "processed" / "credit_default_cleaned.csv"
)

FEATURE_FILE = (
    ROOT / "data" / "processed" / "credit_default_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

SPLIT_FILE = OUTPUT_DIR / "split_indices.csv"
REPORT_FILE = OUTPUT_DIR / "split_report.json"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
N_SPLITS = 5


# =========================================================
# 2. LOAD AND VALIDATE DATA
# =========================================================

def load_datasets():
    """Load original and engineered datasets."""

    if not RAW_PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"Original processed dataset not found: {RAW_PROCESSED_FILE}"
        )

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Engineered dataset not found: {FEATURE_FILE}"
        )

    original_df = pd.read_csv(RAW_PROCESSED_FILE)
    engineered_df = pd.read_csv(FEATURE_FILE)

    if TARGET not in original_df.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    if TARGET not in engineered_df.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    if len(original_df) != len(engineered_df):
        raise ValueError("Dataset row counts do not match.")

    if not original_df[TARGET].equals(engineered_df[TARGET]):
        raise ValueError(
            "Target values or row order do not match."
        )

    original_features = [
        col for col in original_df.columns if col != TARGET
    ]

    missing_features = [
        col for col in original_features
        if col not in engineered_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Original features missing from engineered dataset: "
            f"{missing_features}"
        )

    if not original_df[original_features].equals(
        engineered_df[original_features]
    ):
        raise ValueError(
            "Original feature values or row order do not match."
        )

    if original_df.isnull().any().any():
        raise ValueError(
            "Original dataset contains missing values. "
            "Resolve this before grouping duplicate profiles."
        )

    if not set(original_df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values 0 and 1."
        )

    return original_df, engineered_df


# =========================================================
# 3. CREATE DUPLICATE-PROFILE GROUPS
# =========================================================

def create_groups(original_df: pd.DataFrame):
    """Assign identical original feature profiles to the same group."""

    feature_columns = [
        col for col in original_df.columns if col != TARGET
    ]

    # Factorize returns integer group codes and unique profiles.
    groups, unique_profiles = pd.factorize(
        pd.MultiIndex.from_frame(
            original_df[feature_columns]
        ),
        sort=False,
    )

    unique_count = len(unique_profiles)

    return groups, unique_count


# =========================================================
# 4. GROUP-AWARE STRATIFIED SPLIT
# =========================================================

def create_train_test_split(original_df, groups):
    """Create a reproducible, approximately 80:20 split."""

    X = original_df.drop(columns=[TARGET])
    y = original_df[TARGET]

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    if train_groups.intersection(test_groups):
        raise AssertionError(
            "Duplicate feature groups leaked across train/test."
        )

    if len(train_indices) + len(test_indices) != len(original_df):
        raise AssertionError(
            "Some rows were excluded from the train/test split."
        )

    return train_indices, test_indices


# =========================================================
# 5. SAVE SPLIT INDICES
# =========================================================

def save_split(
    original_df,
    groups,
    train_indices,
    test_indices,
):
    """Save row indices and split assignments."""

    split_labels = [""] * len(original_df)

    for index in train_indices:
        split_labels[index] = "train"

    for index in test_indices:
        split_labels[index] = "test"

    if any(label == "" for label in split_labels):
        raise AssertionError(
            "At least one row has no split assignment."
        )

    split_df = pd.DataFrame({
        "row_index": range(len(original_df)),
        "group_id": groups,
        "split": split_labels,
        TARGET: original_df[TARGET].to_numpy(),
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_df.to_csv(
        SPLIT_FILE,
        index=False,
    )

    return split_df


# =========================================================
# 6. GENERATE SPLIT REPORT
# =========================================================

def generate_report(
    original_df,
    groups,
    train_indices,
    test_indices,
    unique_groups,
):
    """Generate split statistics and validation results."""

    y = original_df[TARGET]

    train_target = y.iloc[train_indices]
    test_target = y.iloc[test_indices]

    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    overlap = train_groups.intersection(test_groups)

    report = {
        "dataset_rows": int(len(original_df)),
        "unique_feature_groups": int(unique_groups),
        "duplicate_profile_rows": int(
            len(original_df) - unique_groups
        ),
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "train_percentage": round(
            len(train_indices) / len(original_df) * 100, 2
        ),
        "test_percentage": round(
            len(test_indices) / len(original_df) * 100, 2
        ),
        "train_default_rate": round(
            float(train_target.mean()), 4
        ),
        "test_default_rate": round(
            float(test_target.mean()), 4
        ),
        "train_class_distribution": {
            str(k): int(v)
            for k, v in train_target.value_counts()
            .sort_index()
            .items()
        },
        "test_class_distribution": {
            str(k): int(v)
            for k, v in test_target.value_counts()
            .sort_index()
            .items()
        },
        "train_test_group_overlap": int(len(overlap)),
        "group_leakage_check_passed": len(overlap) == 0,
        "random_state": RANDOM_STATE,
        "split_method": "StratifiedGroupKFold",
        "number_of_folds": N_SPLITS,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report


# =========================================================
# 7. MAIN EXECUTION
# =========================================================

def run_split():

    print("\nLoading datasets...")

    original_df, engineered_df = load_datasets()

    print("Datasets loaded and aligned successfully.")

    print("\nCreating duplicate-profile groups...")

    groups, unique_groups = create_groups(original_df)

    print(f"Total rows: {len(original_df)}")
    print(f"Unique feature groups: {unique_groups}")
    print(
        "Rows beyond first occurrence per group: "
        f"{len(original_df) - unique_groups}"
    )

    print("\nCreating group-aware train/test split...")

    train_indices, test_indices = create_train_test_split(
        original_df,
        groups,
    )

    split_df = save_split(
        original_df,
        groups,
        train_indices,
        test_indices,
    )

    report = generate_report(
        original_df,
        groups,
        train_indices,
        test_indices,
        unique_groups,
    )

    print("\nSplit completed successfully.")

    print(f"Training rows: {len(train_indices)}")
    print(f"Testing rows: {len(test_indices)}")

    print("\nTraining target distribution:")
    print(
        original_df[TARGET]
        .iloc[train_indices]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTesting target distribution:")
    print(
        original_df[TARGET]
        .iloc[test_indices]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nTrain/test group overlap:",
        report["train_test_group_overlap"],
    )

    print(
        "Group leakage check:",
        report["group_leakage_check_passed"],
    )

    print(f"\nSplit file: {SPLIT_FILE}")
    print(f"Report file: {REPORT_FILE}")

    return split_df


if __name__ == "__main__":
    run_split()
