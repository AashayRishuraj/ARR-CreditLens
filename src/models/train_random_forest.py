
"""Train and evaluate Random Forest credit-risk models."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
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
    """Load original and engineered datasets."""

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
# 3. BUILD RANDOM FOREST PIPELINE
# =========================================================

def build_random_forest_pipeline(X_train):
    """Build preprocessing and Random Forest pipeline."""

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return pipeline


# =========================================================
# 4. GROUP-AWARE CROSS-VALIDATION
# =========================================================

def perform_cross_validation(
    pipeline,
    X_train,
    y_train,
    groups_train,
):
    """Evaluate model using group-aware cross-validation."""

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        groups=groups_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
        error_score="raise",
    )

    summary = {}

    for metric in scoring:

        values = results[f"test_{metric}"]

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "fold_scores": [
                float(value) for value in values
            ],
        }

    return summary


# =========================================================
# 5. TEST-SET EVALUATION
# =========================================================

def evaluate_model(model, X_test, y_test):
    """Evaluate fitted model on untouched test data."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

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
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": matrix.tolist(),
    }


# =========================================================
# 6. TRAIN BOTH FEATURE CONFIGURATIONS
# =========================================================

def train_models(datasets):

    all_results = {}

    for name, data in datasets.items():

        print("\n" + "=" * 60)
        print(f"RANDOM FOREST — {name.upper()} DATASET")
        print("=" * 60)

        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        groups_train = data["groups_train"]

        print("\nTraining rows:", len(X_train))
        print("Testing rows:", len(X_test))
        print("Features:", X_train.shape[1])

        pipeline = build_random_forest_pipeline(X_train)

        print("\nRunning group-aware cross-validation...")

        cv_results = perform_cross_validation(
            pipeline,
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

        pipeline.fit(X_train, y_train)

        print("Final model training completed.")

        print("\nEvaluating on untouched test data...")

        test_results = evaluate_model(
            pipeline,
            X_test,
            y_test,
        )

        print("\nTest-set results:")

        for metric, value in test_results.items():
            print(f"{metric}: {value}")

        model_path = MODEL_DIR / (
            f"random_forest_{name}.joblib"
        )

        joblib.dump(pipeline, model_path)

        all_results[name] = {
            "model": "Random Forest",
            "feature_configuration": name,
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test)),
            "feature_count": int(X_train.shape[1]),
            "cross_validation": cv_results,
            "test_evaluation": test_results,
            "model_path": str(model_path.relative_to(ROOT)),
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": None,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            },
        }

        print("\nModel saved:", model_path)

    return all_results


# =========================================================
# 7. SAVE RESULTS
# =========================================================

def save_results(results):

    report_path = REPORT_DIR / (
        "random_forest_results.json"
    )

    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nResults report saved:")
    print(report_path)


# =========================================================
# 8. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading model datasets...")

    datasets = load_model_data()

    print("Datasets loaded and validated.")

    results = train_models(datasets)

    save_results(results)

    print("\n" + "=" * 60)
    print("RANDOM FOREST TRAINING COMPLETED")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
