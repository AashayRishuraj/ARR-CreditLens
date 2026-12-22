
"""Fairness and sensitive-feature impact analysis."""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
FAIRNESS_DIR = FIGURE_DIR / "fairness"

MODEL_FILE = MODEL_DIR / "final_credit_risk_model.joblib"
FEATURE_FILE = DATA_DIR / "credit_default_features.csv"
SPLIT_FILE = DATA_DIR / "split_indices.csv"

TARGET = "default.payment.next.month"

SENSITIVE_FEATURES = [
    "SEX",
    "MARRIAGE",
]

RANDOM_STATE = 42

FAIRNESS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD MODEL AND TEST DATA
# =========================================================

def load_data():

    required_files = [
        MODEL_FILE,
        FEATURE_FILE,
        SPLIT_FILE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    model_bundle = joblib.load(MODEL_FILE)

    features_df = pd.read_csv(FEATURE_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    if len(features_df) != len(split_df):
        raise ValueError(
            "Feature and split row counts differ."
        )

    if not features_df[TARGET].equals(split_df[TARGET]):
        raise ValueError(
            "Target alignment check failed."
        )

    if split_df["row_index"].tolist() != list(range(len(split_df))):
        raise ValueError(
            "Dataset row indices are not aligned."
        )

    test_mask = split_df["split"].eq("test").to_numpy()

    if not test_mask.any():
        raise ValueError("Test dataset is empty.")

    X = features_df.drop(columns=[TARGET])
    y = features_df[TARGET]

    X_test = X.loc[test_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    if not isinstance(model_bundle, dict):
        raise TypeError("Unexpected model bundle format.")

    required_keys = {"model", "calibrator", "threshold"}

    if not required_keys.issubset(model_bundle):
        raise KeyError(
            f"Model bundle must contain: {required_keys}"
        )

    for feature in SENSITIVE_FEATURES:
        if feature not in X_test.columns:
            raise ValueError(
                f"Sensitive feature missing: {feature}"
            )

    return model_bundle, X_test, y_test


# =========================================================
# 3. GENERATE FINAL MODEL PREDICTIONS
# =========================================================

def predict_test_data(model_bundle, X_test):

    model = model_bundle["model"]
    calibrator = model_bundle["calibrator"]
    threshold = float(model_bundle["threshold"])

    raw_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    clipped_probabilities = np.clip(
        raw_probabilities,
        1e-7,
        1 - 1e-7,
    )

    log_odds = np.log(
        clipped_probabilities /
        (1 - clipped_probabilities)
    ).reshape(-1, 1)

    calibrated_probabilities = calibrator.predict_proba(
        log_odds
    )[:, 1]

    predictions = (
        calibrated_probabilities >= threshold
    ).astype(int)

    return (
        raw_probabilities,
        calibrated_probabilities,
        predictions,
        threshold,
    )


# =========================================================
# 4. CALCULATE GROUP-LEVEL METRICS
# =========================================================

def calculate_group_metrics(
    y_true,
    probabilities,
    predictions,
    group_values,
    feature_name,
    threshold,
):

    results = []

    evaluation_df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "probability": np.asarray(probabilities),
        "prediction": np.asarray(predictions),
        "group": pd.Series(group_values).reset_index(drop=True),
    })

    # Include missing group values as an explicit category.
    evaluation_df["group"] = (
        evaluation_df["group"].astype("object").fillna("Missing")
    )

    for group_value, group_df in evaluation_df.groupby(
        "group",
        sort=True,
        dropna=False,
    ):

        actual = group_df["actual"].astype(int).to_numpy()
        predicted = group_df["prediction"].astype(int).to_numpy()
        probability = group_df["probability"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        support = len(group_df)

        default_count = int(actual.sum())
        non_default_count = int(support - default_count)

        tpr = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else np.nan
        )

        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else np.nan
        )

        fnr = (
            fn / (fn + tp)
            if (fn + tp) > 0
            else np.nan
        )

        tnr = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        precision = (
            precision_score(
                actual,
                predicted,
                zero_division=0,
            )
            if default_count > 0
            else np.nan
        )

        results.append({
            "sensitive_feature": feature_name,
            "group_value": str(group_value),
            "sample_count": int(support),
            "actual_defaults": default_count,
            "actual_non_defaults": non_default_count,
            "observed_default_rate": float(actual.mean()),
            "average_predicted_probability": float(
                probability.mean()
            ),
            "positive_prediction_rate": float(
                predicted.mean()
            ),
            "accuracy": float(
                accuracy_score(actual, predicted)
            ),
            "precision": float(precision),
            "recall_tpr": float(tpr),
            "false_positive_rate": float(fpr),
            "false_negative_rate": float(fnr),
            "true_negative_rate": float(tnr),
            "brier_score": float(
                brier_score_loss(actual, probability)
            ),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "classification_threshold": threshold,
        })

    return results


# =========================================================
# 5. CALCULATE GROUP DISPARITY SUMMARIES
# =========================================================

def calculate_disparity_summary(metrics_df):

    summary = []

    metric_columns = [
        "observed_default_rate",
        "average_predicted_probability",
        "positive_prediction_rate",
        "accuracy",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "false_negative_rate",
        "true_negative_rate",
        "brier_score",
    ]

    for feature_name, feature_df in metrics_df.groupby(
        "sensitive_feature"
    ):

        for metric in metric_columns:

            valid_values = feature_df[metric].dropna()

            if len(valid_values) < 2:
                continue

            minimum = float(valid_values.min())
            maximum = float(valid_values.max())

            summary.append({
                "sensitive_feature": feature_name,
                "metric": metric,
                "minimum_group_value": minimum,
                "maximum_group_value": maximum,
                "absolute_difference": maximum - minimum,
                "ratio_min_to_max": (
                    minimum / maximum
                    if maximum > 0
                    else None
                ),
            })

    return pd.DataFrame(summary)


# =========================================================
# 6. INTERSECTIONAL GROUP ANALYSIS
# =========================================================

def calculate_intersectional_metrics(
    y_true,
    probabilities,
    predictions,
    X_test,
    threshold,
):

    evaluation_df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "probability": np.asarray(probabilities),
        "prediction": np.asarray(predictions),
        "SEX": X_test["SEX"].to_numpy(),
        "MARRIAGE": X_test["MARRIAGE"].to_numpy(),
    })

    evaluation_df["SEX"] = (
        evaluation_df["SEX"].astype("object").fillna("Missing")
    )

    evaluation_df["MARRIAGE"] = (
        evaluation_df["MARRIAGE"].astype("object").fillna("Missing")
    )

    results = []

    for (sex_value, marriage_value), group_df in (
        evaluation_df.groupby(
            ["SEX", "MARRIAGE"],
            sort=True,
            dropna=False,
        )
    ):

        actual = group_df["actual"].astype(int).to_numpy()
        predicted = group_df["prediction"].astype(int).to_numpy()
        probability = group_df["probability"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        results.append({
            "SEX": str(sex_value),
            "MARRIAGE": str(marriage_value),
            "sample_count": int(len(group_df)),
            "observed_default_rate": float(actual.mean()),
            "positive_prediction_rate": float(predicted.mean()),
            "precision": float(
                precision_score(
                    actual,
                    predicted,
                    zero_division=0,
                )
            ),
            "recall_tpr": float(
                recall_score(
                    actual,
                    predicted,
                    zero_division=0,
                )
            ),
            "false_positive_rate": (
                float(fp / (fp + tn))
                if (fp + tn) > 0
                else None
            ),
            "false_negative_rate": (
                float(fn / (fn + tp))
                if (fn + tp) > 0
                else None
            ),
            "brier_score": float(
                brier_score_loss(actual, probability)
            ),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "classification_threshold": threshold,
        })

    return pd.DataFrame(results)


# =========================================================
# 7. GENERATE FAIRNESS VISUALIZATIONS
# =========================================================

def generate_group_plots(metrics_df):

    plot_metrics = [
        ("observed_default_rate", "Observed Default Rate"),
        ("positive_prediction_rate", "Positive Prediction Rate"),
        ("recall_tpr", "True Positive Rate (Recall)"),
        ("false_positive_rate", "False Positive Rate"),
    ]

    for feature_name in SENSITIVE_FEATURES:

        feature_df = metrics_df[
            metrics_df["sensitive_feature"] == feature_name
        ].copy()

        for metric, title in plot_metrics:

            fig, ax = plt.subplots(figsize=(9, 6))

            ax.bar(
                feature_df["group_value"],
                feature_df[metric],
            )

            ax.set_title(
                f"{title} by {feature_name}"
            )

            ax.set_xlabel(
                f"{feature_name} group code"
            )

            ax.set_ylabel(title)

            ax.grid(axis="y", alpha=0.3)

            fig.tight_layout()

            filename = (
                f"{feature_name.lower()}_"
                f"{metric}.png"
            )

            fig.savefig(
                FAIRNESS_DIR / filename,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)


# =========================================================
# 8. SAVE REPORTS
# =========================================================

def save_reports(
    metrics_df,
    disparity_df,
    intersectional_df,
    threshold,
    total_records,
):

    group_path = (
        REPORT_DIR / "fairness_group_metrics.csv"
    )

    disparity_path = (
        REPORT_DIR / "fairness_disparity_summary.csv"
    )

    intersectional_path = (
        REPORT_DIR / "fairness_intersectional_metrics.csv"
    )

    metrics_df.to_csv(
        group_path,
        index=False,
    )

    disparity_df.to_csv(
        disparity_path,
        index=False,
    )

    intersectional_df.to_csv(
        intersectional_path,
        index=False,
    )

    report = {
        "project": "Credit Risk and Loan Default Prediction",
        "model": "Final Tuned XGBoost with Platt Scaling",
        "analysis": "Sensitive-feature fairness diagnostics",
        "evaluation_dataset": "Original held-out test set",
        "test_records": int(total_records),
        "classification_threshold": threshold,
        "sensitive_features": SENSITIVE_FEATURES,
        "group_metrics": metrics_df.to_dict(
            orient="records"
        ),
        "disparity_summary": disparity_df.to_dict(
            orient="records"
        ),
        "intersectional_metrics": intersectional_df.to_dict(
            orient="records"
        ),
        "figures_directory": str(
            FAIRNESS_DIR.relative_to(ROOT)
        ),
        "interpretation_limitations": [
            "Group differences are descriptive and do not establish causality.",
            "Observed default rates may differ because of "
            "historical population differences.",
            "Small groups may have unstable performance estimates.",
            "SEX and MARRIAGE are not automatically justified "
            "as lending decision inputs.",
            "Fairness cannot be established using a single metric or ratio.",
            "This analysis is not a legal compliance assessment.",
        ],
    }

    report_path = (
        REPORT_DIR / "fairness_analysis_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return (
        report_path,
        group_path,
        disparity_path,
        intersectional_path,
    )


# =========================================================
# 9. MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 65)
    print("FAIRNESS AND SENSITIVE FEATURE IMPACT ANALYSIS")
    print("=" * 65)

    print("\nLoading final model and test dataset...")

    (
        model_bundle,
        X_test,
        y_test,
    ) = load_data()

    print("Test records:", len(X_test))
    print(
        "Test default rate:",
        round(float(y_test.mean()), 4),
    )

    print("\nGenerating final model predictions...")

    (
        raw_probabilities,
        calibrated_probabilities,
        predictions,
        threshold,
    ) = predict_test_data(
        model_bundle,
        X_test,
    )

    print("Classification threshold:", threshold)

    # -----------------------------------------------------
    # Individual sensitive-feature analysis
    # -----------------------------------------------------

    all_group_metrics = []

    for feature in SENSITIVE_FEATURES:

        print(
            f"\nAnalyzing groups for {feature}..."
        )

        group_results = calculate_group_metrics(
            y_test,
            calibrated_probabilities,
            predictions,
            X_test[feature],
            feature,
            threshold,
        )

        all_group_metrics.extend(group_results)

    metrics_df = pd.DataFrame(all_group_metrics)

    # -----------------------------------------------------
    # Disparity summaries
    # -----------------------------------------------------

    disparity_df = calculate_disparity_summary(
        metrics_df
    )

    # -----------------------------------------------------
    # Intersectional analysis
    # -----------------------------------------------------

    print("\nCalculating intersectional group metrics...")

    intersectional_df = calculate_intersectional_metrics(
        y_test,
        calibrated_probabilities,
        predictions,
        X_test,
        threshold,
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\nSENSITIVE GROUP PERFORMANCE")

    display_columns = [
        "sensitive_feature",
        "group_value",
        "sample_count",
        "observed_default_rate",
        "positive_prediction_rate",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "false_negative_rate",
        "brier_score",
    ]

    print(
        metrics_df[display_columns].to_string(
            index=False
        )
    )

    print("\nGROUP DISPARITY SUMMARY")

    print(
        disparity_df.to_string(index=False)
    )

    print("\nINTERSECTIONAL GROUP PERFORMANCE")

    print(
        intersectional_df.to_string(index=False)
    )

    # -----------------------------------------------------
    # Visualizations
    # -----------------------------------------------------

    print("\nGenerating fairness visualizations...")

    generate_group_plots(metrics_df)

    # -----------------------------------------------------
    # Save reports
    # -----------------------------------------------------

    (
        report_path,
        group_path,
        disparity_path,
        intersectional_path,
    ) = save_reports(
        metrics_df,
        disparity_df,
        intersectional_df,
        threshold,
        len(X_test),
    )

    print("\nFAIRNESS ANALYSIS COMPLETED")

    print("\nMain report:")
    print(report_path)

    print("\nGroup metrics:")
    print(group_path)

    print("\nDisparity summary:")
    print(disparity_path)

    print("\nIntersectional metrics:")
    print(intersectional_path)

    print("\nFigures:")
    print(FAIRNESS_DIR)

    return {
        "report_path": str(report_path),
        "group_metrics_path": str(group_path),
        "disparity_path": str(disparity_path),
        "intersectional_path": str(intersectional_path),
    }


if __name__ == "__main__":
    main()
