
"""Group-aware hyperparameter optimization for XGBoost."""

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
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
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
N_ITER = 20

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD AND VALIDATE DATA
# =========================================================

def load_engineered_data():
    """Load engineered features and saved train/test split."""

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

    original_features = [
        col for col in original_df.columns if col != TARGET
    ]

    if not original_df[original_features].equals(
        engineered_df[original_features]
    ):
        raise ValueError("Original features are not aligned.")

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
        raise ValueError("Train/test group leakage detected.")

    X = engineered_df.drop(columns=[TARGET])
    y = engineered_df[TARGET]

    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)

    y_train = y.loc[train_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, train_groups


# =========================================================
# 3. BUILD BASE XGBOOST PIPELINE
# =========================================================

def build_pipeline(X_train):
    """Create preprocessing and XGBoost pipeline."""

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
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
# 4. DEFINE SEARCH SPACE
# =========================================================

def get_parameter_space():
    """Return XGBoost hyperparameter search space."""

    return {
        "classifier__n_estimators": [
            200,
            300,
            400,
            500,
        ],
        "classifier__max_depth": [
            3,
            4,
            5,
            6,
        ],
        "classifier__learning_rate": [
            0.01,
            0.03,
            0.05,
            0.07,
            0.1,
        ],
        "classifier__subsample": [
            0.7,
            0.8,
            0.9,
            1.0,
        ],
        "classifier__colsample_bytree": [
            0.7,
            0.8,
            0.9,
            1.0,
        ],
        "classifier__min_child_weight": [
            1,
            3,
            5,
            7,
        ],
        "classifier__reg_lambda": [
            0.5,
            1.0,
            2.0,
            5.0,
        ],
        "classifier__scale_pos_weight": [
            1.0,
            2.0,
            3.0,
            3.5,
            4.0,
        ],
    }


# =========================================================
# 5. PERFORM HYPERPARAMETER SEARCH
# =========================================================

def tune_model(
    X_train,
    y_train,
    groups_train,
):
    """Perform group-aware randomized hyperparameter search."""

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    pipeline = build_pipeline(X_train)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=get_parameter_space(),
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=2,
        return_train_score=False,
        error_score="raise",
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train,
    )

    return search


# =========================================================
# 6. EVALUATE BEST MODEL
# =========================================================

def evaluate_model(model, X_test, y_test):
    """Evaluate selected model on untouched test data."""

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
# 7. SAVE RESULTS
# =========================================================

def save_results(results):

    report_path = REPORT_DIR / "xgboost_tuning_results.json"

    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nTuning report saved:")
    print(report_path)


# =========================================================
# 8. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading engineered model datasets...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
    ) = load_engineered_data()

    print("Datasets loaded and validated.")

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Features:", X_train.shape[1])
    print("Unique training groups:", len(np.unique(groups_train)))

    print("\nStarting randomized hyperparameter optimization...")

    search = tune_model(
        X_train,
        y_train,
        groups_train,
    )

    print("\nHyperparameter optimization completed.")

    print("\nBest cross-validation ROC-AUC:")
    print(f"{search.best_score_:.4f}")

    print("\nBest hyperparameters:")

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print("\nEvaluating best model on untouched test data...")

    test_results = evaluate_model(
        search.best_estimator_,
        X_test,
        y_test,
    )

    print("\nTuned model test results:")

    for metric, value in test_results.items():
        print(f"{metric}: {value}")

    model_path = MODEL_DIR / "xgboost_tuned_engineered.joblib"

    joblib.dump(
        search.best_estimator_,
        model_path,
    )

    print("\nTuned model saved:")
    print(model_path)

    cv_results = search.cv_results_

    best_index = search.best_index_

    results = {
        "model": "Tuned XGBoost",
        "feature_configuration": "engineered",
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "feature_count": int(X_train.shape[1]),
        "cross_validation_best_roc_auc": float(
            search.best_score_
        ),
        "best_parameters": search.best_params_,
        "test_evaluation": test_results,
        "search_configuration": {
            "method": "RandomizedSearchCV",
            "iterations": N_ITER,
            "folds": N_SPLITS,
            "scoring": "roc_auc",
            "random_state": RANDOM_STATE,
            "group_aware": True,
        },
        "best_cv_std": float(
            cv_results["std_test_score"][best_index]
        ),
        "model_path": str(model_path.relative_to(ROOT)),
    }

    save_results(results)

    print("\n" + "=" * 60)
    print("XGBOOST HYPERPARAMETER OPTIMIZATION COMPLETED")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
