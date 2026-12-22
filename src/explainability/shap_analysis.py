
"""SHAP explainability analysis for the final credit-risk model."""

from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
EXPLAINABILITY_DIR = FIGURE_DIR / "shap"

MODEL_FILE = MODEL_DIR / "final_credit_risk_model.joblib"
FEATURE_FILE = DATA_DIR / "credit_default_features.csv"
SPLIT_FILE = DATA_DIR / "split_indices.csv"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
EXPLANATION_SAMPLE_SIZE = 2000
TOP_FEATURES = 20

EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD FINAL MODEL AND DATA
# =========================================================

def load_data():

    for path in [MODEL_FILE, FEATURE_FILE, SPLIT_FILE]:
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
        raise TypeError("Unexpected final model bundle format.")

    required_keys = {"model", "calibrator", "threshold"}

    if not required_keys.issubset(model_bundle):
        raise KeyError(
            f"Model bundle must contain: {required_keys}"
        )

    return model_bundle, X_test, y_test


# =========================================================
# 3. TRANSFORM TEST FEATURES
# =========================================================

def transform_features(model_bundle, X_test):

    pipeline = model_bundle["model"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Apply the already-fitted preprocessing pipeline.
    X_transformed = preprocessor.transform(X_test)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    X_transformed = np.asarray(
        X_transformed,
        dtype=np.float32,
    )

    feature_names = preprocessor.get_feature_names_out()

    if X_transformed.shape[1] != len(feature_names):
        raise ValueError(
            "Transformed feature count does not match feature names."
        )

    transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names,
    )

    return classifier, transformed_df


# =========================================================
# 4. COMPUTE SHAP VALUES
# =========================================================

def calculate_shap_values(classifier, transformed_df):

    sample_size = min(
        EXPLANATION_SAMPLE_SIZE,
        len(transformed_df),
    )

    # Preserve original test row indices.
    sample_df = transformed_df.sample(
        n=sample_size,
        random_state=RANDOM_STATE,
    ).sort_index()

    print("\nSelected explanation records:", len(sample_df))
    print("Transformed features:", sample_df.shape[1])

    print("\nInitializing SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(classifier)

    print("Computing SHAP values...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        shap_values = explainer.shap_values(
            sample_df,
            check_additivity=True,
        )

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    if shap_values.shape != sample_df.shape:
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; "
            f"expected {sample_df.shape}."
        )

    print("SHAP values calculated successfully.")

    return explainer, sample_df, shap_values


# =========================================================
# 5. GLOBAL FEATURE IMPORTANCE
# =========================================================

def calculate_global_importance(sample_df, shap_values):

    mean_absolute_shap = np.abs(
        shap_values
    ).mean(axis=0)

    total_importance = mean_absolute_shap.sum()

    if total_importance > 0:
        importance_percentages = (
            mean_absolute_shap / total_importance * 100
        )
    else:
        importance_percentages = np.zeros_like(
            mean_absolute_shap
        )

    importance_df = pd.DataFrame({
        "feature": sample_df.columns,
        "mean_absolute_shap": mean_absolute_shap,
        "importance_percentage": importance_percentages,
    })

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["importance_rank"] = (
        np.arange(1, len(importance_df) + 1)
    )

    return importance_df


# =========================================================
# 6. GENERATE GLOBAL SHAP PLOTS
# =========================================================

def generate_global_plots(
    sample_df,
    shap_values,
    importance_df,
):

    print("\nGenerating SHAP beeswarm plot...")

    shap.summary_plot(
        shap_values,
        sample_df,
        max_display=TOP_FEATURES,
        show=False,
    )

    plt.title(
        "SHAP Summary: Feature Impact on Default Predictions",
        pad=15,
    )

    plt.tight_layout()

    plt.savefig(
        EXPLAINABILITY_DIR / "shap_summary_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    print("Generating SHAP importance bar chart...")

    top_features = importance_df.head(
        TOP_FEATURES
    ).sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"],
    )

    ax.set_title("Top SHAP Feature Importance")
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        EXPLAINABILITY_DIR / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =========================================================
# 7. GENERATE DEPENDENCE PLOTS
# =========================================================

def generate_dependence_plots(
    sample_df,
    shap_values,
    importance_df,
):

    top_features = importance_df.head(5)[
        "feature"
    ].tolist()

    print("\nGenerating SHAP dependence plots...")

    for rank, feature in enumerate(top_features, start=1):

        print(
            f"Dependence plot {rank}/5: {feature}"
        )

        shap.dependence_plot(
            feature,
            shap_values,
            sample_df,
            interaction_index="auto",
            show=False,
        )

        plt.title(
            f"SHAP Dependence Plot: {feature}"
        )

        plt.tight_layout()

        safe_name = (
            feature
            .replace("/", "_")
            .replace(" ", "_")
            .replace("[", "")
            .replace("]", "")
        )

        plt.savefig(
            EXPLAINABILITY_DIR
            / f"shap_dependence_{safe_name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close("all")


# =========================================================
# 8. INDIVIDUAL CUSTOMER EXPLANATION
# =========================================================

def generate_individual_explanation(
    explainer,
    sample_df,
    shap_values,
    model_bundle,
    X_test,
    y_test,
):

    print("\nGenerating individual customer explanation...")

    customer_index = 0

    customer_features = sample_df.iloc[
        customer_index
    ]

    customer_shap_values = shap_values[
        customer_index
    ]

    # Map the sampled row back to the original test dataset.
    original_test_index = int(
        sample_df.index[customer_index]
    )

    original_customer = X_test.iloc[
        original_test_index
    ]

    actual_target = int(
        y_test.iloc[original_test_index]
    )

    # Original model probability.
    final_pipeline = model_bundle["model"]

    raw_probability = float(
        final_pipeline.predict_proba(
            X_test.iloc[[original_test_index]]
        )[0, 1]
    )

    # Apply Platt calibration.
    clipped_probability = np.clip(
        raw_probability,
        1e-7,
        1 - 1e-7,
    )

    log_odds = np.log(
        clipped_probability / (1 - clipped_probability)
    ).reshape(-1, 1)

    calibrator = model_bundle["calibrator"]

    calibrated_probability = float(
        calibrator.predict_proba(log_odds)[0, 1]
    )

    threshold = float(
        model_bundle["threshold"]
    )

    predicted_class = int(
        calibrated_probability >= threshold
    )

    expected_value = float(
        np.asarray(
            explainer.expected_value
        ).reshape(-1)[-1]
    )

    explanation = shap.Explanation(
        values=customer_shap_values,
        base_values=expected_value,
        data=customer_features.to_numpy(),
        feature_names=sample_df.columns.tolist(),
    )

    print("Generating individual waterfall plot...")

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False,
    )

    plt.title(
        "Individual Customer SHAP Explanation",
        pad=15,
    )

    plt.tight_layout()

    plt.savefig(
        EXPLAINABILITY_DIR / "shap_individual_waterfall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    positive_indices = np.argsort(
        customer_shap_values
    )[::-1][:5]

    negative_indices = np.argsort(
        customer_shap_values
    )[:5]

    positive_features = [
        {
            "feature": str(sample_df.columns[index]),
            "shap_value": float(
                customer_shap_values[index]
            ),
        }
        for index in positive_indices
    ]

    negative_features = [
        {
            "feature": str(sample_df.columns[index]),
            "shap_value": float(
                customer_shap_values[index]
            ),
        }
        for index in negative_indices
    ]

    original_features = {
        str(key): (
            None if pd.isna(value)
            else value.item() if isinstance(value, np.generic)
            else value
        )
        for key, value in original_customer.items()
    }

    return {
        "explained_sample_index": int(customer_index),
        "original_test_row_index": original_test_index,
        "actual_target": actual_target,
        "actual_target_label": (
            "Default" if actual_target == 1 else "Non-default"
        ),
        "raw_model_probability": raw_probability,
        "calibrated_default_probability": calibrated_probability,
        "classification_threshold": threshold,
        "predicted_class": predicted_class,
        "predicted_class_label": (
            "Default" if predicted_class == 1 else "Non-default"
        ),
        "base_value": expected_value,
        "original_customer_features": original_features,
        "top_positive_features": positive_features,
        "top_negative_features": negative_features,
        "output_scale": "XGBoost raw margin (log-odds)",
        "note": (
            "Positive SHAP values push the XGBoost output toward "
            "the default class. Negative values push it toward "
            "the non-default class. The calibrated probability "
            "is calculated separately using Platt Scaling."
        ),
    }


# =========================================================
# 9. SAVE REPORT
# =========================================================

def save_report(
    importance_df,
    sample_df,
    individual_results,
):

    importance_path = (
        REPORT_DIR / "shap_global_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_path,
        index=False,
    )

    report = {
        "project": "Credit Risk and Loan Default Prediction",
        "model": "Final Tuned XGBoost",
        "explanation_method": "SHAP TreeExplainer",
        "explained_records": int(len(sample_df)),
        "transformed_feature_count": int(sample_df.shape[1]),
        "output_scale": "Raw XGBoost margin (log-odds)",
        "top_features": (
            importance_df.head(20).to_dict(
                orient="records"
            )
        ),
        "individual_explanation": individual_results,
        "figures_directory": str(
            EXPLAINABILITY_DIR.relative_to(ROOT)
        ),
        "importance_csv": str(
            importance_path.relative_to(ROOT)
        ),
        "interpretation_note": (
            "SHAP values explain the XGBoost model's raw margin, "
            "not the final Platt-calibrated probability. Positive "
            "values increase the model output toward default; "
            "negative values decrease it."
        ),
    }

    report_path = REPORT_DIR / "shap_analysis_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report_path, importance_path


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 65)
    print("SHAP MODEL EXPLAINABILITY ANALYSIS")
    print("=" * 65)

    print("\nLoading final model and test dataset...")

    model_bundle, X_test, y_test = load_data()

    print("Test records:", len(X_test))
    print(
        "Test default rate:",
        round(float(y_test.mean()), 4),
    )

    print("\nTransforming test features...")

    classifier, transformed_df = transform_features(
        model_bundle,
        X_test,
    )

    explainer, sample_df, shap_values = calculate_shap_values(
        classifier,
        transformed_df,
    )

    print("\nCalculating global feature importance...")

    importance_df = calculate_global_importance(
        sample_df,
        shap_values,
    )

    print("\nTOP 20 SHAP FEATURES")

    print(
        importance_df.head(20).to_string(index=False)
    )

    generate_global_plots(
        sample_df,
        shap_values,
        importance_df,
    )

    generate_dependence_plots(
        sample_df,
        shap_values,
        importance_df,
    )

    individual_results = generate_individual_explanation(
        explainer,
        sample_df,
        shap_values,
        model_bundle,
        X_test,
        y_test,
    )

    report_path, importance_path = save_report(
        importance_df,
        sample_df,
        individual_results,
    )

    print("\nINDIVIDUAL CUSTOMER EXPLANATION")

    print(
        json.dumps(
            individual_results,
            indent=2,
        )
    )

    print("\nSHAP ANALYSIS COMPLETED")

    print("\nReport:")
    print(report_path)

    print("\nGlobal importance:")
    print(importance_path)

    print("\nFigures:")
    print(EXPLAINABILITY_DIR)

    return {
        "report_path": str(report_path),
        "importance_path": str(importance_path),
        "explained_records": len(sample_df),
    }


if __name__ == "__main__":
    main()
