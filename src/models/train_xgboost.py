
"""Train and evaluate XGBoost credit-risk models."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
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

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
N_SPLITS = 5

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD AND VALIDATE DATA
# =========================================================

def load_model_data():
    """Load original, engineered and split datasets."""

    for file_path in [
        SPLIT_FILE,
        ORIGINAL_FILE,
        FEATURE_FILE,
    ]:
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
        raise ValueError("Target mismatch between datasets.")

    if not original_df[TARGET].equals(split_df[TARGET]):
        raise ValueError("Target mismatch between dataset and split.")

    if split_df["row_index"].tolist() != list(range(len(original_df))):
        raise ValueError("Split row indices are not aligned.")

    if split_df["split"].isnull().any():
        raise ValueError("Missing split assignments detected.")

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
        raise ValueError("Group leakage detected.")

    datasets = {}

    for name, dataframe in [
        ("original", original_df),
        ("engineered", engineered_df),
    ]:

        X = dataframe.drop(columns=[TARGET])
        y = dataframe[TARGET]

        datasets[name] = {
            "X_train": X.loc[train_mask].reset_index(drop=True),
            "X_test": X.loc[test_mask].reset_index(drop=True),
            "y_train": y.loc[train_mask].reset_index(drop=True),
            "y_test": y.loc[test_mask].reset_index(drop=True),
            "groups_train": train_groups,
        }

    return datasets


# =========================================================
# 3. CALCULATE CLASS IMBALANCE WEIGHT
# =========================================================

def calculate_scale_pos_weight(y):
    """Calculate negative-to-positive class ratio."""

    class_counts = y.value_counts()

    negatives = int(class_counts.get(0, 0))
    positives = int(class_counts.get(1, 0))

    if positives == 0:
        raise ValueError("Training data contains no positive cases.")

    return negatives / positives


# =========================================================
# 4. BUILD XGBOOST PIPELINE
# =========================================================

def build_xgboost_pipeline(X_train, y_train):
    """Build preprocessing and XGBoost pipeline."""

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    scale_pos_weight = calculate_scale_pos_weight(y_train)

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return pipeline


# =========================================================
# 5. GROUP-AWARE CROSS-VALIDATION
# =========================================================

def perform_cross_validation(
    X_train,
    y_train,
    groups_train,
):
    """Perform group-aware CV with fold-specific class weights."""

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring_metrics = {
        "roc_auc": roc_auc_score,
        "pr_auc": average_precision_score,
        "accuracy": accuracy_score,
        "precision": precision_score,
        "recall": recall_score,
        "f1": f1_score,
    }

    fold_results = {
        metric: [] for metric in scoring_metrics
    }

    for fold_number, (train_idx, validation_idx) in enumerate(
        cv.split(X_train, y_train, groups=groups_train),
        start=1,
    ):

        print(f"\nCross-validation fold {fold_number}/{N_SPLITS}")

        X_fold_train = X_train.iloc[train_idx]
        X_fold_validation = X_train.iloc[validation_idx]

        y_fold_train = y_train.iloc[train_idx]
        y_fold_validation = y_train.iloc[validation_idx]

        fold_groups_train = groups_train[train_idx]
        fold_groups_validation = groups_train[validation_idx]

        if set(fold_groups_train).intersection(
            set(fold_groups_validation)
        ):
            raise ValueError(
                f"Group leakage detected in fold {fold_number}."
            )

        pipeline = build_xgboost_pipeline(
            X_fold_train,
            y_fold_train,
        )

        pipeline.fit(
            X_fold_train,
            y_fold_train,
        )

        predictions = pipeline.predict(X_fold_validation)

        probabilities = pipeline.predict_proba(
            X_fold_validation
        )[:, 1]

        fold_results["roc_auc"].append(
            roc_auc_score(y_fold_validation, probabilities)
        )

        fold_results["pr_auc"].append(
            average_precision_score(
                y_fold_validation,
                probabilities,
            )
        )

        fold_results["accuracy"].append(
            accuracy_score(y_fold_validation, predictions)
        )

        fold_results["precision"].append(
            precision_score(
                y_fold_validation,
                predictions,
                zero_division=0,
            )
        )

        fold_results["recall"].append(
            recall_score(
                y_fold_validation,
                predictions,
                zero_division=0,
            )
        )

        fold_results["f1"].append(
            f1_score(
                y_fold_validation,
                predictions,
                zero_division=0,
            )
        )

    summary = {}

    for metric, values in fold_results.items():

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "fold_scores": [
                float(value) for value in values
            ],
        }

    return summary


# =========================================================
# 6. FINAL TEST EVALUATION
# =========================================================

def evaluate_model(model, X_test, y_test):
    """Evaluate fitted model on untouched test data."""

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(
                y_test,
                probabilities,
            )
        ),
        "confusion_matrix": matrix.tolist(),
    }


# =========================================================
# 7. TRAIN BOTH FEATURE CONFIGURATIONS
# =========================================================

def train_models(datasets):

    all_results = {}

    for name, data in datasets.items():

        print("\n" + "=" * 60)
        print(f"XGBOOST — {name.upper()} DATASET")
        print("=" * 60)

        X_train = data["X_train"]
        X_test = data["X_test"]

        y_train = data["y_train"]
        y_test = data["y_test"]

        groups_train = data["groups_train"]

        print("\nTraining rows:", len(X_train))
        print("Testing rows:", len(X_test))
        print("Features:", X_train.shape[1])

        print(
            "\nTraining class weight:",
            round(calculate_scale_pos_weight(y_train), 4),
        )

        print("\nRunning group-aware cross-validation...")

        cv_results = perform_cross_validation(
            X_train,
            y_train,
            groups_train,
        )

        print("\nCross-validation results:")

        for metric, values in cv_results.items():

            print(
                f"{metric.upper():12s}: "
                f"{values['mean']:.4f} "
                f"+/- {values['std']:.4f}"
            )

        print("\nFitting final model on complete training data...")

        final_pipeline = build_xgboost_pipeline(
            X_train,
            y_train,
        )

        final_pipeline.fit(
            X_train,
            y_train,
        )

        print("Final model training completed.")

        print("\nEvaluating on untouched test data...")

        test_results = evaluate_model(
            final_pipeline,
            X_test,
            y_test,
        )

        print("\nTest-set results:")

        for metric, value in test_results.items():
            print(f"{metric}: {value}")

        model_path = MODEL_DIR / (
            f"xgboost_{name}.joblib"
        )

        joblib.dump(
            final_pipeline,
            model_path,
        )

        all_results[name] = {
            "model": "XGBoost",
            "feature_configuration": name,
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test)),
            "feature_count": int(X_train.shape[1]),
            "scale_pos_weight": float(
                calculate_scale_pos_weight(y_train)
            ),
            "cross_validation": cv_results,
            "test_evaluation": test_results,
            "model_path": str(model_path.relative_to(ROOT)),
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 3,
                "reg_lambda": 1.0,
                "random_state": RANDOM_STATE,
            },
        }

        print("\nModel saved:", model_path)

    return all_results


# =========================================================
# 8. SAVE RESULTS
# =========================================================

def save_results(results):

    report_path = REPORT_DIR / "xgboost_results.json"

    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nResults report saved:")
    print(report_path)


# =========================================================
# 9. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading model datasets...")

    datasets = load_model_data()

    print("Datasets loaded and validated.")

    results = train_models(datasets)

    save_results(results)

    print("\n" + "=" * 60)
    print("XGBOOST TRAINING COMPLETED")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
