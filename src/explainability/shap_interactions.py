
"""SHAP interaction analysis for the final credit-risk model."""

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
INTERACTION_DIR = FIGURE_DIR / "shap_interactions"

MODEL_FILE = MODEL_DIR / "final_credit_risk_model.joblib"
FEATURE_FILE = DATA_DIR / "credit_default_features.csv"
SPLIT_FILE = DATA_DIR / "split_indices.csv"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42
SAMPLE_SIZE = 500
TOP_PAIRS = 20
TOP_FEATURES = 15

INTERACTION_DIR.mkdir(parents=True, exist_ok=True)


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
        raise TypeError(
            "Unexpected final model bundle format."
        )

    if "model" not in model_bundle:
        raise KeyError(
            "Final model bundle does not contain 'model'."
        )

    return model_bundle, X_test, y_test


# =========================================================
# 3. TRANSFORM TEST FEATURES
# =========================================================

def transform_features(model_bundle, X_test):

    pipeline = model_bundle["model"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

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
# 4. COMPUTE SHAP INTERACTION VALUES
# =========================================================

def calculate_interactions(classifier, transformed_df):

    sample_size = min(
        SAMPLE_SIZE,
        len(transformed_df),
    )

    sample_df = transformed_df.sample(
        n=sample_size,
        random_state=RANDOM_STATE,
    ).sort_index()

    print("\nSelected interaction records:", len(sample_df))
    print("Transformed features:", sample_df.shape[1])

    print("\nInitializing SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(classifier)

    print(
        "\nComputing SHAP interaction values. "
        "This may take some time..."
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        interaction_values = explainer.shap_interaction_values(
            sample_df
        )

    # Handle SHAP output formats.
    if isinstance(interaction_values, list):
        interaction_values = interaction_values[-1]

    interaction_values = np.asarray(interaction_values)

    # Handle a possible class dimension.
    if interaction_values.ndim == 4:
        interaction_values = interaction_values[:, :, :, -1]

    expected_shape = (
        len(sample_df),
        sample_df.shape[1],
        sample_df.shape[1],
    )

    if interaction_values.shape != expected_shape:
        raise ValueError(
            f"Unexpected interaction shape: "
            f"{interaction_values.shape}; "
            f"expected {expected_shape}."
        )

    if not np.isfinite(interaction_values).all():
        raise ValueError(
            "SHAP interaction values contain non-finite values."
        )

    print("SHAP interaction values calculated successfully.")

    return sample_df, interaction_values


# =========================================================
# 5. CALCULATE FEATURE INTERACTION IMPORTANCE
# =========================================================

def calculate_interaction_importance(
    sample_df,
    interaction_values,
):

    feature_names = sample_df.columns.tolist()

    mean_absolute_interactions = np.abs(
        interaction_values
    ).mean(axis=0)

    feature_count = len(feature_names)

    # Extract each unique pair once.
    upper_indices = np.triu_indices(
        feature_count,
        k=1,
    )

    pair_values = mean_absolute_interactions[
        upper_indices
    ]

    pair_df = pd.DataFrame({
        "feature_1": [
            feature_names[index]
            for index in upper_indices[0]
        ],
        "feature_2": [
            feature_names[index]
            for index in upper_indices[1]
        ],
        "mean_absolute_interaction": pair_values,
    })

    pair_df = pair_df.sort_values(
        "mean_absolute_interaction",
        ascending=False,
    ).reset_index(drop=True)

    pair_df.insert(
        0,
        "interaction_rank",
        np.arange(1, len(pair_df) + 1),
    )

    return mean_absolute_interactions, pair_df


# =========================================================
# 6. FEATURE-LEVEL INTERACTION IMPORTANCE
# =========================================================

def calculate_feature_interaction_importance(
    sample_df,
    mean_absolute_interactions,
):

    feature_names = sample_df.columns.tolist()

    interaction_matrix = mean_absolute_interactions.copy()

    # Remove diagonal main effects.
    np.fill_diagonal(
        interaction_matrix,
        0,
    )

    feature_scores = interaction_matrix.sum(axis=1)

    feature_df = pd.DataFrame({
        "feature": feature_names,
        "total_interaction_importance": feature_scores,
    })

    feature_df = feature_df.sort_values(
        "total_interaction_importance",
        ascending=False,
    ).reset_index(drop=True)

    feature_df["interaction_rank"] = (
        np.arange(1, len(feature_df) + 1)
    )

    return feature_df


# =========================================================
# 7. GENERATE TOP INTERACTION PAIR CHART
# =========================================================

def generate_top_pair_plot(pair_df):

    top_pairs = pair_df.head(TOP_PAIRS).copy()

    top_pairs["pair_label"] = (
        top_pairs["feature_1"]
        + " × "
        + top_pairs["feature_2"]
    )

    top_pairs = top_pairs.sort_values(
        "mean_absolute_interaction",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(12, 9))

    ax.barh(
        top_pairs["pair_label"],
        top_pairs["mean_absolute_interaction"],
    )

    ax.set_title("Top SHAP Feature Interaction Pairs")
    ax.set_xlabel("Mean Absolute SHAP Interaction Value")
    ax.set_ylabel("Feature Pair")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        INTERACTION_DIR / "top_interaction_pairs.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =========================================================
# 8. GENERATE INTERACTION HEATMAP
# =========================================================

def generate_interaction_heatmap(
    sample_df,
    mean_absolute_interactions,
    feature_interaction_df,
):

    top_features = feature_interaction_df.head(
        TOP_FEATURES
    )["feature"].tolist()

    feature_indices = [
        sample_df.columns.get_loc(feature)
        for feature in top_features
    ]

    heatmap_values = mean_absolute_interactions[
        np.ix_(feature_indices, feature_indices)
    ].copy()

    # Exclude main effects from the interaction heatmap.
    np.fill_diagonal(
        heatmap_values,
        0,
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(
        heatmap_values,
        aspect="auto",
    )

    ax.set_xticks(range(len(top_features)))
    ax.set_yticks(range(len(top_features)))

    ax.set_xticklabels(
        top_features,
        rotation=75,
        ha="right",
    )

    ax.set_yticklabels(top_features)

    ax.set_title(
        "SHAP Interaction Heatmap: Top Features"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean Absolute Interaction Value",
    )

    fig.tight_layout()

    fig.savefig(
        INTERACTION_DIR / "interaction_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =========================================================
# 9. SAVE INTERACTION REPORTS
# =========================================================

def save_reports(
    pair_df,
    feature_df,
    sample_df,
):

    pair_path = (
        REPORT_DIR / "shap_interaction_pairs.csv"
    )

    feature_path = (
        REPORT_DIR / "shap_feature_interaction_importance.csv"
    )

    pair_df.to_csv(
        pair_path,
        index=False,
    )

    feature_df.to_csv(
        feature_path,
        index=False,
    )

    report = {
        "project": "Credit Risk and Loan Default Prediction",
        "model": "Final Tuned XGBoost",
        "explanation_method": "SHAP TreeExplainer",
        "analysis_type": "SHAP feature interaction analysis",
        "explained_records": int(len(sample_df)),
        "transformed_feature_count": int(sample_df.shape[1]),
        "top_interaction_pairs": (
            pair_df.head(TOP_PAIRS).to_dict(
                orient="records"
            )
        ),
        "top_interacting_features": (
            feature_df.head(TOP_FEATURES).to_dict(
                orient="records"
            )
        ),
        "output_scale": "XGBoost raw margin (log-odds)",
        "interpretation_note": (
            "Interaction values measure the contribution of "
            "feature pairs to the model's raw output. They do not "
            "establish causality. The interaction matrix diagonal "
            "represents main effects and is excluded from pair "
            "ranking and the interaction heatmap."
        ),
        "pair_csv": str(pair_path.relative_to(ROOT)),
        "feature_csv": str(feature_path.relative_to(ROOT)),
        "figures_directory": str(
            INTERACTION_DIR.relative_to(ROOT)
        ),
    }

    report_path = (
        REPORT_DIR / "shap_interaction_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report_path, pair_path, feature_path


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 65)
    print("SHAP INTERACTION ANALYSIS")
    print("=" * 65)

    print("\nLoading final model and test data...")

    model_bundle, X_test, y_test = load_data()

    print("Test records:", len(X_test))
    print(
        "Test default rate:",
        round(float(y_test.mean()), 4),
    )

    print("\nTransforming features...")

    classifier, transformed_df = transform_features(
        model_bundle,
        X_test,
    )

    sample_df, interaction_values = calculate_interactions(
        classifier,
        transformed_df,
    )

    print("\nCalculating interaction importance...")

    mean_absolute_interactions, pair_df = (
        calculate_interaction_importance(
            sample_df,
            interaction_values,
        )
    )

    feature_df = calculate_feature_interaction_importance(
        sample_df,
        mean_absolute_interactions,
    )

    print("\nTOP 20 FEATURE INTERACTION PAIRS")

    print(
        pair_df.head(20).to_string(index=False)
    )

    print("\nTOP 15 INTERACTING FEATURES")

    print(
        feature_df.head(15).to_string(index=False)
    )

    print("\nGenerating interaction visualizations...")

    generate_top_pair_plot(pair_df)

    generate_interaction_heatmap(
        sample_df,
        mean_absolute_interactions,
        feature_df,
    )

    report_path, pair_path, feature_path = save_reports(
        pair_df,
        feature_df,
        sample_df,
    )

    print("\nSHAP INTERACTION ANALYSIS COMPLETED")

    print("\nInteraction report:")
    print(report_path)

    print("\nInteraction pairs:")
    print(pair_path)

    print("\nFeature interaction importance:")
    print(feature_path)

    print("\nFigures:")
    print(INTERACTION_DIR)

    return {
        "report_path": str(report_path),
        "pair_path": str(pair_path),
        "feature_path": str(feature_path),
        "explained_records": len(sample_df),
    }


if __name__ == "__main__":
    main()
