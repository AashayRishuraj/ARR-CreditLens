
"""Group-aware classification threshold optimization."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.models.calibrate_model import (
    build_model_pipeline,
    probability_to_log_odds,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

FEATURE_FILE = PROCESSED_DIR / "credit_default_features.csv"
ORIGINAL_FILE = PROCESSED_DIR / "credit_default_cleaned.csv"
SPLIT_FILE = PROCESSED_DIR / "split_indices.csv"

TUNING_REPORT = REPORT_DIR / "xgboost_tuning_results.json"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
N_SPLITS = 5

MODEL_FOLDS = [0, 1, 2]
CALIBRATION_FOLD = 3
VALIDATION_FOLD = 4

THRESHOLDS = np.round(
    np.arange(0.10, 0.901, 0.01),
    2,
)

RECALL_TARGETS = [0.50, 0.60, 0.70, 0.80]

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD DATA
# =========================================================

def load_data():

    required_files = [
        FEATURE_FILE,
        ORIGINAL_FILE,
        SPLIT_FILE,
        TUNING_REPORT,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    features_df = pd.read_csv(FEATURE_FILE)
    original_df = pd.read_csv(ORIGINAL_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    if not (
        len(features_df) == len(original_df) == len(split_df)
    ):
        raise ValueError("Dataset row counts do not match.")

    if not features_df[TARGET].equals(original_df[TARGET]):
        raise ValueError("Target columns do not match.")

    if not features_df[TARGET].equals(split_df[TARGET]):
        raise ValueError("Split target does not match dataset.")

    if split_df["row_index"].tolist() != list(range(len(split_df))):
        raise ValueError("Split row indices are not aligned.")

    train_mask = split_df["split"].eq("train").to_numpy()
    test_mask = split_df["split"].eq("test").to_numpy()

    if not train_mask.any() or not test_mask.any():
        raise ValueError("Training or test split is empty.")

    train_groups = split_df.loc[
        train_mask, "group_id"
    ].to_numpy()

    test_groups = split_df.loc[
        test_mask, "group_id"
    ].to_numpy()

    if set(train_groups).intersection(set(test_groups)):
        raise ValueError("Train/test group leakage detected.")

    X = features_df.drop(columns=[TARGET])
    y = features_df[TARGET]

    X_train = X.loc[train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].reset_index(drop=True)

    groups_train = train_groups

    with TUNING_REPORT.open("r", encoding="utf-8") as file:
        tuning_results = json.load(file)

    best_parameters = tuning_results["best_parameters"]

    return X_train, y_train, groups_train, best_parameters


# =========================================================
# 3. GENERATE THREE GROUP-AWARE DATA PARTITIONS
# =========================================================

def create_partitions(X_train, y_train, groups_train):

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(
        splitter.split(
            X_train,
            y_train,
            groups=groups_train,
        )
    )

    model_indices = np.concatenate([
        folds[index][1]
        for index in MODEL_FOLDS
    ])

    calibration_indices = folds[CALIBRATION_FOLD][1]
    validation_indices = folds[VALIDATION_FOLD][1]

    partitions = {
        "model": model_indices,
        "calibration": calibration_indices,
        "validation": validation_indices,
    }

    # Confirm no row overlap.
    if len(model_indices) != len(set(model_indices)):
        raise ValueError("Duplicate model-training indices.")

    if len(calibration_indices) != len(set(calibration_indices)):
        raise ValueError("Duplicate calibration indices.")

    if len(validation_indices) != len(set(validation_indices)):
        raise ValueError("Duplicate validation indices.")

    # Confirm no group overlap.
    group_sets = {
        name: set(groups_train[indices])
        for name, indices in partitions.items()
    }

    names = list(group_sets)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if group_sets[names[i]].intersection(
                group_sets[names[j]]
            ):
                raise ValueError(
                    f"Group leakage between {names[i]} and {names[j]}."
                )

    return partitions


# =========================================================
# 4. FIT MODEL AND CALIBRATOR
# =========================================================

def train_and_calibrate(
    X_train,
    y_train,
    partitions,
    best_parameters,
):

    model_indices = partitions["model"]
    calibration_indices = partitions["calibration"]

    X_model = X_train.iloc[model_indices]
    y_model = y_train.iloc[model_indices]

    X_calibration = X_train.iloc[calibration_indices]
    y_calibration = y_train.iloc[calibration_indices]

    print("\nTraining tuned XGBoost...")

    model = build_model_pipeline(
        X_model,
        best_parameters,
    )

    model.fit(X_model, y_model)

    print("Base model trained.")

    print("\nFitting Platt Scaling calibrator...")

    calibration_probabilities = model.predict_proba(
        X_calibration
    )[:, 1]

    calibration_features = probability_to_log_odds(
        calibration_probabilities
    )

    calibrator = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(
        calibration_features,
        y_calibration,
    )

    print("Calibrator fitted.")

    return model, calibrator


# =========================================================
# 5. GENERATE VALIDATION PROBABILITIES
# =========================================================

def get_calibrated_probabilities(
    model,
    calibrator,
    X_validation,
):

    raw_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    calibration_features = probability_to_log_odds(
        raw_probabilities
    )

    calibrated_probabilities = calibrator.predict_proba(
        calibration_features
    )[:, 1]

    return calibrated_probabilities


# =========================================================
# 6. EVALUATE THRESHOLDS
# =========================================================

def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def find_recall_thresholds(results):

    recommendations = {}

    for target_recall in RECALL_TARGETS:

        eligible = [
            result
            for result in results
            if result["recall"] >= target_recall
        ]

        if not eligible:
            recommendations[str(target_recall)] = None
            continue

        best = max(
            eligible,
            key=lambda item: (
                item["precision"],
                item["balanced_accuracy"],
            ),
        )

        recommendations[str(target_recall)] = best

    return recommendations


# =========================================================
# 7. MAIN
# =========================================================

def main():

    print("\nLoading training data...")

    (
        X_train,
        y_train,
        groups_train,
        best_parameters,
    ) = load_data()

    print("Training dataset:", X_train.shape)

    print("\nCreating group-aware partitions...")

    partitions = create_partitions(
        X_train,
        y_train,
        groups_train,
    )

    for name, indices in partitions.items():
        print(
            f"{name.capitalize()} rows: {len(indices)}"
        )
        print(
            f"{name.capitalize()} default rate: "
            f"{y_train.iloc[indices].mean():.4f}"
        )

    print("\nTraining model and calibrator...")

    model, calibrator = train_and_calibrate(
        X_train,
        y_train,
        partitions,
        best_parameters,
    )

    validation_indices = partitions["validation"]

    X_validation = X_train.iloc[validation_indices]
    y_validation = y_train.iloc[validation_indices]

    print("\nGenerating validation probabilities...")

    probabilities = get_calibrated_probabilities(
        model,
        calibrator,
        X_validation,
    )

    print("Validation probabilities generated.")

    print("\nEvaluating classification thresholds...")

    results = [
        evaluate_threshold(
            y_validation,
            probabilities,
            threshold,
        )
        for threshold in THRESHOLDS
    ]

    results_df = pd.DataFrame(results)

    best_f1 = max(
        results,
        key=lambda item: item["f1"],
    )

    best_balanced_accuracy = max(
        results,
        key=lambda item: item["balanced_accuracy"],
    )

    recall_recommendations = find_recall_thresholds(
        results
    )

    default_threshold = next(
        result
        for result in results
        if result["threshold"] == 0.50
    )

    print("\nDEFAULT THRESHOLD: 0.50")

    for key, value in default_threshold.items():
        print(f"{key}: {value}")

    print("\nBEST F1 THRESHOLD")

    for key, value in best_f1.items():
        print(f"{key}: {value}")

    print("\nBEST BALANCED ACCURACY THRESHOLD")

    for key, value in best_balanced_accuracy.items():
        print(f"{key}: {value}")

    print("\nBEST THRESHOLDS FOR RECALL TARGETS")

    for target, recommendation in recall_recommendations.items():

        print(f"\nTarget recall: {float(target):.0%}")

        if recommendation is None:
            print("No threshold achieved this recall.")
        else:
            print(
                f"Threshold: {recommendation['threshold']:.2f}"
            )
            print(
                f"Precision: {recommendation['precision']:.4f}"
            )
            print(
                f"Recall: {recommendation['recall']:.4f}"
            )
            print(
                f"F1: {recommendation['f1']:.4f}"
            )

    # Save complete threshold table.
    csv_path = REPORT_DIR / "threshold_comparison.csv"

    results_df.to_csv(
        csv_path,
        index=False,
    )

    # Save a separate validation model bundle for reproducibility.
    model_bundle = {
        "base_model": model,
        "calibrator": calibrator,
        "calibration_method": "Platt Scaling",
        "feature_configuration": "engineered",
        "threshold": float(best_f1["threshold"]),
        "threshold_selection_metric": "F1-score",
        "purpose": (
            "Training-validation threshold analysis; "
            "not the final full-training production model."
        ),
    }

    model_path = MODEL_DIR / "xgboost_threshold_validation_bundle.joblib"

    joblib.dump(
        model_bundle,
        model_path,
    )

    report = {
        "model": "Tuned XGBoost with Platt Scaling",
        "method": "Group-aware three-part training split",
        "random_state": RANDOM_STATE,
        "model_training_rows": int(
            len(partitions["model"])
        ),
        "calibration_rows": int(
            len(partitions["calibration"])
        ),
        "threshold_validation_rows": int(
            len(partitions["validation"])
        ),
        "validation_default_rate": float(
            y_validation.mean()
        ),
        "threshold_range": [
            float(THRESHOLDS.min()),
            float(THRESHOLDS.max()),
        ],
        "default_threshold": default_threshold,
        "best_f1_threshold": best_f1,
        "best_balanced_accuracy_threshold": (
            best_balanced_accuracy
        ),
        "recall_target_recommendations": (
            recall_recommendations
        ),
        "model_path": str(model_path.relative_to(ROOT)),
        "threshold_table_path": str(csv_path.relative_to(ROOT)),
        "warning": (
            "Threshold results are based on training-only validation. "
            "The test set was not used. Final test evaluation should "
            "be performed after the threshold is selected."
        ),
    }

    report_path = REPORT_DIR / "threshold_optimization_results.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nSaved threshold comparison:")
    print(csv_path)

    print("\nSaved threshold report:")
    print(report_path)

    print("\nThreshold optimization completed successfully.")

    return report


if __name__ == "__main__":
    main()
