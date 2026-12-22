
"""Train, calibrate and evaluate the final credit-risk model."""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.models.calibrate_model import probability_to_log_odds


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FEATURE_FILE = DATA_DIR / "credit_default_features.csv"
ORIGINAL_FILE = DATA_DIR / "credit_default_cleaned.csv"
SPLIT_FILE = DATA_DIR / "split_indices.csv"

TUNING_REPORT = REPORT_DIR / "xgboost_tuning_results.json"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
N_SPLITS = 5
FINAL_THRESHOLD = 0.25

MODEL_NAME = "Final Tuned XGBoost with Platt Scaling"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD AND VALIDATE DATA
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
        raise ValueError("Original and engineered targets differ.")

    if not features_df[TARGET].equals(split_df[TARGET]):
        raise ValueError("Split target does not match dataset.")

    if split_df["row_index"].tolist() != list(range(len(split_df))):
        raise ValueError("Row indices are not aligned.")

    if split_df["split"].isnull().any():
        raise ValueError("Missing split assignments.")

    if set(split_df["split"].unique()) != {"train", "test"}:
        raise ValueError("Unexpected split labels.")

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

    X = features_df.drop(columns=[TARGET])
    y = features_df[TARGET]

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
# 3. BUILD FINAL XGBOOST PIPELINE
# =========================================================

def build_final_pipeline(X_train, best_parameters):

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
# 4. GENERATE OUT-OF-FOLD TRAINING PREDICTIONS
# =========================================================

def generate_oof_probabilities(
    X_train,
    y_train,
    groups_train,
    best_parameters,
):
    """
    Generate predictions for each training row using a model
    that was not trained on that row or its duplicate group.

    These predictions are used exclusively to fit the
    probability calibration layer.
    """

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = np.full(
        len(X_train),
        np.nan,
        dtype=float,
    )

    fold_details = []

    print("\nGenerating group-aware out-of-fold predictions...")

    for fold_number, (train_idx, validation_idx) in enumerate(
        splitter.split(
            X_train,
            y_train,
            groups=groups_train,
        ),
        start=1,
    ):

        train_group_set = set(groups_train[train_idx])
        validation_group_set = set(groups_train[validation_idx])

        if train_group_set.intersection(validation_group_set):
            raise ValueError(
                f"Group leakage detected in fold {fold_number}."
            )

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        X_fold_validation = X_train.iloc[validation_idx]

        print(
            f"\nTraining fold {fold_number}/{N_SPLITS}..."
        )

        fold_model = build_final_pipeline(
            X_fold_train,
            best_parameters,
        )

        fold_model.fit(
            X_fold_train,
            y_fold_train,
        )

        fold_probabilities = fold_model.predict_proba(
            X_fold_validation
        )[:, 1]

        oof_probabilities[validation_idx] = fold_probabilities

        fold_details.append({
            "fold": fold_number,
            "training_rows": int(len(train_idx)),
            "validation_rows": int(len(validation_idx)),
            "training_default_rate": float(
                y_fold_train.mean()
            ),
            "validation_default_rate": float(
                y_train.iloc[validation_idx].mean()
            ),
        })

        print(
            f"Fold {fold_number} completed."
        )

    if np.isnan(oof_probabilities).any():
        raise ValueError(
            "Some training rows do not have OOF predictions."
        )

    return oof_probabilities, fold_details


# =========================================================
# 5. FIT FINAL CALIBRATOR
# =========================================================

def fit_final_calibrator(y_train, oof_probabilities):

    print("\nFitting final Platt Scaling calibrator...")

    calibration_features = probability_to_log_odds(
        oof_probabilities
    )

    calibrator = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(
        calibration_features,
        y_train,
    )

    print("Final calibrator fitted.")

    return calibrator


# =========================================================
# 6. TRAIN FINAL MODEL ON ALL TRAINING DATA
# =========================================================

def train_final_model(
    X_train,
    y_train,
    best_parameters,
):

    print("\nTraining final XGBoost on all training records...")

    final_model = build_final_pipeline(
        X_train,
        best_parameters,
    )

    final_model.fit(
        X_train,
        y_train,
    )

    print("Final model training completed.")

    return final_model


# =========================================================
# 7. PREDICT CALIBRATED PROBABILITIES
# =========================================================

def predict_calibrated_probabilities(
    model,
    calibrator,
    X,
):

    raw_probabilities = model.predict_proba(X)[:, 1]

    calibration_features = probability_to_log_odds(
        raw_probabilities
    )

    calibrated_probabilities = calibrator.predict_proba(
        calibration_features
    )[:, 1]

    return raw_probabilities, calibrated_probabilities


# =========================================================
# 8. EVALUATE FINAL MODEL
# =========================================================

def evaluate_model(
    y_true,
    raw_probabilities,
    calibrated_probabilities,
):

    predictions = (
        calibrated_probabilities >= FINAL_THRESHOLD
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    results = {
        "threshold": FINAL_THRESHOLD,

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

        "f1_score": float(
            f1_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                calibrated_probabilities,
            )
        ),

        "pr_auc": float(
            average_precision_score(
                y_true,
                calibrated_probabilities,
            )
        ),

        "brier_score_uncalibrated": float(
            brier_score_loss(
                y_true,
                raw_probabilities,
            )
        ),

        "brier_score_calibrated": float(
            brier_score_loss(
                y_true,
                calibrated_probabilities,
            )
        ),

        "log_loss_uncalibrated": float(
            log_loss(
                y_true,
                raw_probabilities,
                labels=[0, 1],
            )
        ),

        "log_loss_calibrated": float(
            log_loss(
                y_true,
                calibrated_probabilities,
                labels=[0, 1],
            )
        ),

        "confusion_matrix": matrix.tolist(),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Non-default", "Default"],
            output_dict=True,
            zero_division=0,
        ),
    }

    return results, predictions


# =========================================================
# 9. GENERATE EVALUATION FIGURES
# =========================================================

def generate_figures(
    y_test,
    raw_probabilities,
    calibrated_probabilities,
    predictions,
):

    # -----------------------------------------------------
    # Confusion matrix
    # -----------------------------------------------------

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix)

    ax.set_title(
        f"Final Model Confusion Matrix (Threshold {FINAL_THRESHOLD})"
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Non-default", "Default"])
    ax.set_yticklabels(["Non-default", "Default"])

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                fontsize=12,
            )

    fig.colorbar(image, ax=ax, label="Number of records")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # -----------------------------------------------------
    # ROC curve
    # -----------------------------------------------------

    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_test,
        calibrated_probabilities,
    )

    roc_auc = roc_auc_score(
        y_test,
        calibrated_probabilities,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"XGBoost (AUC = {roc_auc:.4f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set_title("Final Model ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # -----------------------------------------------------
    # Precision-recall curve
    # -----------------------------------------------------

    precision_values, recall_values, _ = (
        precision_recall_curve(
            y_test,
            calibrated_probabilities,
        )
    )

    pr_auc = average_precision_score(
        y_test,
        calibrated_probabilities,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        recall_values,
        precision_values,
        label=f"XGBoost (AP = {pr_auc:.4f})",
    )

    ax.set_title("Final Model Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # -----------------------------------------------------
    # Calibration curve
    # -----------------------------------------------------

    fraction_positive_raw, mean_predicted_raw = calibration_curve(
        y_test,
        raw_probabilities,
        n_bins=10,
        strategy="quantile",
    )

    fraction_positive_calibrated, mean_predicted_calibrated = (
        calibration_curve(
            y_test,
            calibrated_probabilities,
            n_bins=10,
            strategy="quantile",
        )
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        mean_predicted_raw,
        fraction_positive_raw,
        marker="o",
        label="Uncalibrated",
    )

    ax.plot(
        mean_predicted_calibrated,
        fraction_positive_calibrated,
        marker="o",
        label="Platt calibrated",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    ax.set_title("Final Model Calibration Curve")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default frequency")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_calibration_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nFour evaluation figures generated.")


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 65)
    print("FINAL CREDIT RISK MODEL TRAINING")
    print("=" * 65)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        best_parameters,
    ) = load_data()

    print("\nDataset information:")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training features:", X_train.shape[1])
    print("Test default rate:", round(float(y_test.mean()), 4))

    # Step 1: OOF predictions.
    oof_probabilities, fold_details = (
        generate_oof_probabilities(
            X_train,
            y_train,
            groups_train,
            best_parameters,
        )
    )

    # Step 2: Fit calibrator using OOF training predictions.
    calibrator = fit_final_calibrator(
        y_train,
        oof_probabilities,
    )

    # Step 3: Train final model using all training records.
    final_model = train_final_model(
        X_train,
        y_train,
        best_parameters,
    )

    # Step 4: Predict test probabilities once.
    print("\nEvaluating on untouched test data...")

    raw_probabilities, calibrated_probabilities = (
        predict_calibrated_probabilities(
            final_model,
            calibrator,
            X_test,
        )
    )

    # Step 5: Final evaluation.
    results, predictions = evaluate_model(
        y_test,
        raw_probabilities,
        calibrated_probabilities,
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 50)

    for metric, value in results.items():

        if metric == "classification_report":
            continue

        print(f"{metric}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-default", "Default"],
            zero_division=0,
        )
    )

    # Step 6: Generate figures.
    print("\nGenerating evaluation figures...")

    generate_figures(
        y_test,
        raw_probabilities,
        calibrated_probabilities,
        predictions,
    )

    # Step 7: Save final model.
    model_bundle = {
        "model": final_model,
        "calibrator": calibrator,
        "threshold": FINAL_THRESHOLD,
        "calibration_method": "Platt Scaling",
        "model_type": "XGBoost",
        "feature_configuration": "engineered",
        "feature_columns": X_train.columns.tolist(),
        "target_column": TARGET,
    }

    model_path = MODEL_DIR / "final_credit_risk_model.joblib"

    joblib.dump(
        model_bundle,
        model_path,
    )

    # Step 8: Save report.
    report = {
        "project": "Credit Risk and Loan Default Prediction",
        "model": MODEL_NAME,
        "dataset": "UCI Default of Credit Card Clients",
        "feature_configuration": "engineered",
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X_train.shape[1]),
        "default_threshold": FINAL_THRESHOLD,
        "calibration_method": "Platt Scaling",
        "cross_validation": {
            "method": "StratifiedGroupKFold",
            "folds": N_SPLITS,
            "fold_details": fold_details,
        },
        "best_hyperparameters": best_parameters,
        "test_metrics": results,
        "model_path": str(model_path.relative_to(ROOT)),
        "figure_directory": str(FIGURE_DIR.relative_to(ROOT)),
        "methodology_note": (
            "Calibration was fitted using out-of-fold predictions "
            "generated exclusively from the training set. The final "
            "base model was fitted on all training records. The test "
            "set was not used for model fitting, calibration or "
            "threshold selection."
        ),
    }

    report_path = REPORT_DIR / "final_model_evaluation.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL SAVED SUCCESSFULLY")
    print("=" * 65)

    print("\nModel:")
    print(model_path)

    print("\nEvaluation report:")
    print(report_path)

    print("\nFigures:")
    print(FIGURE_DIR)

    print("\nFinal model training and evaluation completed.")

    return report


if __name__ == "__main__":
    main()
