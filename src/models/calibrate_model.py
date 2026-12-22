
"""Probability calibration for tuned XGBoost using Platt Scaling."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SPLIT_FILE = PROCESSED_DIR / "split_indices.csv"
ORIGINAL_FILE = PROCESSED_DIR / "credit_default_cleaned.csv"
FEATURE_FILE = PROCESSED_DIR / "credit_default_features.csv"

TUNING_REPORT = REPORT_DIR / "xgboost_tuning_results.json"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
CALIBRATION_FOLDS = 5

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD AND VALIDATE DATA
# =========================================================

def load_data():
    """Load engineered dataset and saved split."""

    required_files = [
        ORIGINAL_FILE,
        FEATURE_FILE,
        SPLIT_FILE,
        TUNING_REPORT,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    original_df = pd.read_csv(ORIGINAL_FILE)
    engineered_df = pd.read_csv(FEATURE_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    if not (
        len(original_df) == len(engineered_df) == len(split_df)
    ):
        raise ValueError("Dataset row counts do not match.")

    if not original_df[TARGET].equals(engineered_df[TARGET]):
        raise ValueError("Original and engineered targets differ.")

    if not original_df[TARGET].equals(split_df[TARGET]):
        raise ValueError("Split target does not match dataset target.")

    original_features = [
        column for column in original_df.columns
        if column != TARGET
    ]

    if not original_df[original_features].equals(
        engineered_df[original_features]
    ):
        raise ValueError("Original features are not aligned.")

    if split_df["row_index"].tolist() != list(range(len(original_df))):
        raise ValueError("Split row indices are not aligned.")

    if split_df["split"].isnull().any():
        raise ValueError("Missing split assignments.")

    if set(split_df["split"].unique()) != {"train", "test"}:
        raise ValueError("Invalid split labels.")

    train_mask = split_df["split"].eq("train").to_numpy()
    test_mask = split_df["split"].eq("test").to_numpy()

    train_groups = split_df.loc[
        train_mask, "group_id"
    ].to_numpy()

    test_groups = split_df.loc[
        test_mask, "group_id"
    ].to_numpy()

    if set(train_groups).intersection(set(test_groups)):
        raise ValueError("Train/test group leakage detected.")

    X = engineered_df.drop(columns=[TARGET])
    y = engineered_df[TARGET]

    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)

    y_train = y.loc[train_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    with TUNING_REPORT.open("r", encoding="utf-8") as file:
        tuning_results = json.load(file)

    best_parameters = tuning_results["best_parameters"]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        best_parameters,
    )


# =========================================================
# 3. BUILD TUNED XGBOOST PIPELINE
# =========================================================

def build_model_pipeline(X_train, best_parameters):
    """Build pipeline using tuned XGBoost parameters."""

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    model_parameters = {
        key.replace("classifier__", ""): value
        for key, value in best_parameters.items()
    }

    classifier = XGBClassifier(
        **model_parameters,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


# =========================================================
# 4. CREATE GROUP-AWARE CALIBRATION SPLIT
# =========================================================

def create_calibration_split(
    X_train,
    y_train,
    groups_train,
):
    """
    Reserve one group-aware fold for calibration.

    The remaining four folds are used for base model training.
    """

    splitter = StratifiedGroupKFold(
        n_splits=CALIBRATION_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    model_indices, calibration_indices = next(
        splitter.split(
            X_train,
            y_train,
            groups=groups_train,
        )
    )

    model_groups = set(groups_train[model_indices])
    calibration_groups = set(groups_train[calibration_indices])

    if model_groups.intersection(calibration_groups):
        raise ValueError(
            "Group leakage detected between model and calibration data."
        )

    return model_indices, calibration_indices


# =========================================================
# 5. PLATT SCALING
# =========================================================

def probability_to_log_odds(probabilities):
    """Convert probabilities to numerically stable log odds."""

    probabilities = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7,
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


def fit_calibrator(base_model, X_calibration, y_calibration):
    """Fit sigmoid calibration using calibration data only."""

    raw_probabilities = base_model.predict_proba(
        X_calibration
    )[:, 1]

    calibration_features = probability_to_log_odds(
        raw_probabilities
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

    return calibrator


def calibrated_predict_proba(
    base_model,
    calibrator,
    X,
):
    """Generate calibrated default probabilities."""

    raw_probabilities = base_model.predict_proba(X)[:, 1]

    calibration_features = probability_to_log_odds(
        raw_probabilities
    )

    return calibrator.predict_proba(
        calibration_features
    )[:, 1]


# =========================================================
# 6. EVALUATE PROBABILITIES
# =========================================================

def evaluate_probabilities(y_true, probabilities):
    """Calculate classification and probability metrics."""

    predictions = (probabilities >= 0.5).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    return {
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
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),
        "confusion_matrix": matrix.tolist(),
    }


# =========================================================
# 7. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading datasets and tuned parameters...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        best_parameters,
    ) = load_data()

    print("Datasets loaded successfully.")

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print("\nCreating group-aware calibration split...")

    model_indices, calibration_indices = create_calibration_split(
        X_train,
        y_train,
        groups_train,
    )

    X_model = X_train.iloc[model_indices]
    y_model = y_train.iloc[model_indices]

    X_calibration = X_train.iloc[calibration_indices]
    y_calibration = y_train.iloc[calibration_indices]

    print("Model-training rows:", len(X_model))
    print("Calibration rows:", len(X_calibration))
    print("Test rows:", len(X_test))

    print("\nCalibration class distribution:")
    print(y_calibration.value_counts().sort_index().to_string())

    print("\nTraining tuned XGBoost model...")

    base_model = build_model_pipeline(
        X_model,
        best_parameters,
    )

    base_model.fit(
        X_model,
        y_model,
    )

    print("Base model training completed.")

    print("\nFitting Platt calibration layer...")

    calibrator = fit_calibrator(
        base_model,
        X_calibration,
        y_calibration,
    )

    print("Probability calibrator fitted.")

    print("\nGenerating test probabilities...")

    raw_probabilities = base_model.predict_proba(
        X_test
    )[:, 1]

    calibrated_probabilities = calibrated_predict_proba(
        base_model,
        calibrator,
        X_test,
    )

    raw_results = evaluate_probabilities(
        y_test,
        raw_probabilities,
    )

    calibrated_results = evaluate_probabilities(
        y_test,
        calibrated_probabilities,
    )

    print("\nUNCALIBRATED TEST RESULTS")

    for metric, value in raw_results.items():
        print(f"{metric}: {value}")

    print("\nCALIBRATED TEST RESULTS")

    for metric, value in calibrated_results.items():
        print(f"{metric}: {value}")

    print("\nSaving calibrated model components...")

    model_bundle = {
        "base_model": base_model,
        "calibrator": calibrator,
        "calibration_method": "Platt Scaling",
        "probability_input": "base model probability log odds",
        "feature_configuration": "engineered",
        "threshold": 0.5,
    }

    model_path = MODEL_DIR / "xgboost_calibrated_engineered.joblib"

    joblib.dump(
        model_bundle,
        model_path,
    )

    report = {
        "model": "Tuned XGBoost with Platt Scaling",
        "feature_configuration": "engineered",
        "model_training_rows": int(len(X_model)),
        "calibration_rows": int(len(X_calibration)),
        "test_rows": int(len(X_test)),
        "calibration_method": "Platt Scaling",
        "calibration_split_method": "StratifiedGroupKFold",
        "calibration_random_state": RANDOM_STATE,
        "threshold": 0.5,
        "uncalibrated_test_results": raw_results,
        "calibrated_test_results": calibrated_results,
        "model_path": str(model_path.relative_to(ROOT)),
    }

    report_path = REPORT_DIR / "calibration_results.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nCalibrated model saved:")
    print(model_path)

    print("\nCalibration report saved:")
    print(report_path)

    print("\nProbability calibration completed successfully.")

    return report


if __name__ == "__main__":
    main()
