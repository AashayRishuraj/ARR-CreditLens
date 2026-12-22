
"""Build a consolidated model explainability and fairness report."""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports"

SHAP_REPORT = REPORT_DIR / "shap_analysis_report.json"
SHAP_IMPORTANCE = REPORT_DIR / "shap_global_feature_importance.csv"
INTERACTION_REPORT = REPORT_DIR / "shap_interaction_report.json"
FAIRNESS_REPORT = REPORT_DIR / "fairness_analysis_report.json"
FINAL_EVALUATION = REPORT_DIR / "final_model_evaluation.json"

OUTPUT_MD = REPORT_DIR / "model_explainability_fairness_report.md"
OUTPUT_JSON = REPORT_DIR / "model_explainability_fairness_summary.json"

MIN_GROUP_SIZE = 30


def load_json(path: Path) -> dict:
    """Load a JSON report and validate its root structure."""
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")

    return data


def check_required_files() -> None:
    """Check that all source reports are present."""
    required = [
        SHAP_REPORT,
        SHAP_IMPORTANCE,
        INTERACTION_REPORT,
        FAIRNESS_REPORT,
        FINAL_EVALUATION,
    ]
    missing = [path for path in required if not path.exists()]

    if missing:
        details = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "The following required report files are missing:\n"
            f"{details}"
        )


def json_safe(value):
    """Convert NumPy values and non-finite numbers to JSON-safe values."""
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def format_percent(value, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{digits}f}%"


def format_number(value, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}"


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table."""
    if frame.empty:
        return "_No records available._"

    table = frame.copy().fillna("N/A").astype(str)
    headers = list(table.columns)
    separator = ["---"] * len(headers)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]

    for row in table.values.tolist():
        cells = [
            value.replace("|", "\\|").replace("\n", " ")
            for value in row
        ]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def require_columns(
    frame: pd.DataFrame,
    columns: list,
    description: str,
) -> None:
    """Raise a clear error if a required column is absent."""
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{description} is missing columns: {sorted(missing)}"
        )


def prepare_importance_table(
    importance_df: pd.DataFrame,
) -> tuple:
    """Prepare global SHAP importance data for the report."""
    columns = [
        "feature",
        "mean_absolute_shap",
        "importance_percentage",
        "importance_rank",
    ]
    require_columns(
        importance_df,
        columns,
        "SHAP importance CSV",
    )

    top_features = (
        importance_df.sort_values("importance_rank")
        .head(20)
        .copy()
    )

    table = top_features[columns].copy()
    table["mean_absolute_shap"] = (
        table["mean_absolute_shap"].map(format_number)
    )
    table["importance_percentage"] = (
        table["importance_percentage"].map(
            lambda value: f"{float(value):.2f}%"
        )
    )
    table.columns = [
        "Rank",
        "Transformed feature",
        "Mean |SHAP|",
        "Importance",
    ]

    return top_features, table


def prepare_interaction_tables(
    interaction_data: dict,
) -> tuple:
    """Prepare the strongest interaction pairs and features."""
    pairs = interaction_data.get("top_interaction_pairs", [])
    features = interaction_data.get("top_interacting_features", [])

    if not pairs:
        raise ValueError("No SHAP interaction pairs found.")

    pair_df = pd.DataFrame(pairs).head(10)
    pair_columns = [
        "interaction_rank",
        "feature_1",
        "feature_2",
        "mean_absolute_interaction",
    ]
    require_columns(
        pair_df,
        pair_columns,
        "SHAP interaction pairs",
    )

    pair_table = pair_df[pair_columns].copy()
    pair_table["mean_absolute_interaction"] = (
        pair_table["mean_absolute_interaction"].map(format_number)
    )
    pair_table.columns = [
        "Rank",
        "Feature 1",
        "Feature 2",
        "Mean absolute interaction",
    ]

    feature_df = pd.DataFrame(features).head(10)
    if feature_df.empty:
        feature_table = pd.DataFrame()
    else:
        feature_table = feature_df.rename(
            columns={
                "interaction_rank": "Rank",
                "feature": "Feature",
                "total_interaction_importance": "Total interaction importance",
            }
        )
        value_column = "Total interaction importance"
        if value_column in feature_table.columns:
            feature_table[value_column] = (
                feature_table[value_column].map(format_number)
            )

    return pair_table, feature_table


def prepare_fairness_tables(
    fairness_data: dict,
) -> tuple:
    """Prepare demographic and intersectional fairness tables."""
    groups = pd.DataFrame(fairness_data.get("group_metrics", []))
    disparities = pd.DataFrame(
        fairness_data.get("disparity_summary", [])
    )
    intersectional = pd.DataFrame(
        fairness_data.get("intersectional_metrics", [])
    )

    if groups.empty:
        raise ValueError("No fairness group metrics found.")

    group_columns = [
        "sensitive_feature",
        "group_value",
        "sample_count",
        "observed_default_rate",
        "positive_prediction_rate",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "brier_score",
    ]
    require_columns(groups, group_columns, "Fairness group metrics")

    group_table = groups[group_columns].copy()
    rate_columns = [
        "observed_default_rate",
        "positive_prediction_rate",
        "precision",
        "recall_tpr",
        "false_positive_rate",
    ]

    for column in rate_columns:
        group_table[column] = group_table[column].map(format_percent)

    group_table["brier_score"] = (
        group_table["brier_score"].map(format_number)
    )
    group_table.columns = [
        "Sensitive feature",
        "Group code",
        "Sample count",
        "Observed default rate",
        "Positive prediction rate",
        "Precision",
        "Recall / TPR",
        "False-positive rate",
        "Brier score",
    ]

    disparity_table = pd.DataFrame()
    if not disparities.empty:
        disparity_columns = [
            "sensitive_feature",
            "metric",
            "absolute_difference",
            "ratio_min_to_max",
        ]
        require_columns(
            disparities,
            disparity_columns,
            "Fairness disparity summary",
        )
        disparity_table = disparities[disparity_columns].copy()

        for column in ["absolute_difference", "ratio_min_to_max"]:
            disparity_table[column] = (
                disparity_table[column].map(format_number)
            )

        disparity_table.columns = [
            "Sensitive feature",
            "Metric",
            "Absolute difference",
            "Minimum / maximum ratio",
        ]

    intersectional_table = pd.DataFrame()
    excluded_count = 0

    if not intersectional.empty:
        intersection_columns = [
            "SEX",
            "MARRIAGE",
            "sample_count",
            "observed_default_rate",
            "positive_prediction_rate",
            "precision",
            "recall_tpr",
            "false_positive_rate",
        ]
        require_columns(
            intersectional,
            intersection_columns,
            "Intersectional fairness metrics",
        )

        reliable = intersectional[
            intersectional["sample_count"] >= MIN_GROUP_SIZE
        ].copy()

        excluded_count = int(
            (intersectional["sample_count"] < MIN_GROUP_SIZE).sum()
        )

        if not reliable.empty:
            intersectional_table = reliable[
                intersection_columns
            ].copy()

            for column in rate_columns:
                intersectional_table[column] = (
                    intersectional_table[column].map(format_percent)
                )

            intersectional_table.columns = [
                "SEX code",
                "MARRIAGE code",
                "Sample count",
                "Observed default rate",
                "Positive prediction rate",
                "Precision",
                "Recall / TPR",
                "False-positive rate",
            ]

    return (
        groups,
        group_table,
        disparity_table,
        intersectional_table,
        excluded_count,
    )


def prepare_individual_table(features: list) -> pd.DataFrame:
    """Prepare individual positive or negative SHAP contributions."""
    frame = pd.DataFrame(features)
    if frame.empty:
        return frame

    require_columns(
        frame,
        ["feature", "shap_value"],
        "Individual SHAP contributions",
    )

    frame = frame.rename(
        columns={
            "feature": "Feature",
            "shap_value": "SHAP value",
        }
    )
    frame["SHAP value"] = frame["SHAP value"].map(format_number)
    return frame


def calculate_group_gap(
    groups: pd.DataFrame,
    metric: str,
):
    """Calculate max-minus-min gap across available SEX groups."""
    values = groups[metric].dropna()
    if len(values) < 2:
        return None
    return float(values.max() - values.min())


def build_markdown_report(
    summary: dict,
    shap_data: dict,
    interaction_data: dict,
    fairness_data: dict,
    metrics: dict,
    individual: dict,
    importance_table: pd.DataFrame,
    pair_table: pd.DataFrame,
    feature_table: pd.DataFrame,
    fairness_table: pd.DataFrame,
    disparity_table: pd.DataFrame,
    intersectional_table: pd.DataFrame,
    positive_table: pd.DataFrame,
    negative_table: pd.DataFrame,
) -> str:
    """Build the Markdown report using short source lines."""
    threshold = summary["classification_threshold"]
    gaps = summary["fairness_gaps"]

    report = [
        "# Credit Risk and Loan Default Prediction",
        "",
        "## Model Explainability and Fairness Interpretation Report",
        "",
        f"**Dataset:** {summary['dataset']}",
        "",
        f"**Model:** {summary['model']}",
        "",
        f"**Training records:** {summary['training_rows']}",
        "",
        f"**Held-out test records:** {summary['test_rows']}",
        "",
        f"**Predictor count:** {summary['feature_count']}",
        "",
        f"**Classification threshold:** {threshold:.2f}",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        (
            "The final model is a tuned XGBoost classifier with "
            "Platt probability calibration."
        ),
        "",
        "It was evaluated on a held-out test set.",
        "",
        f"- Accuracy: {format_percent(metrics.get('accuracy'))}",
        f"- Precision: {format_percent(metrics.get('precision'))}",
        f"- Recall: {format_percent(metrics.get('recall'))}",
        f"- F1 score: {format_number(metrics.get('f1_score'))}",
        f"- ROC-AUC: {format_number(metrics.get('roc_auc'))}",
        f"- PR-AUC: {format_number(metrics.get('pr_auc'))}",
        "",
        (
            "The most influential global SHAP feature was "
            f"**{summary['top_global_shap_features'][0]['feature']}**."
        ),
        "",
        (
            "The strongest SHAP interaction was "
            f"**{summary['top_shap_interaction_pairs'][0]['feature_1']} "
            "× "
            f"{summary['top_shap_interaction_pairs'][0]['feature_2']}**."
        ),
        "",
        (
            "Fairness analysis identified measurable group-level "
            "differences. These are descriptive findings, not proof "
            "of discrimination or causality."
        ),
        "",
        "## 2. Final Model Performance",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Accuracy | {format_percent(metrics.get('accuracy'))} |",
        f"| Precision | {format_percent(metrics.get('precision'))} |",
        f"| Recall | {format_percent(metrics.get('recall'))} |",
        f"| F1 score | {format_number(metrics.get('f1_score'))} |",
        (
            "| Balanced accuracy | "
            f"{format_percent(metrics.get('balanced_accuracy'))} |"
        ),
        f"| ROC-AUC | {format_number(metrics.get('roc_auc'))} |",
        f"| PR-AUC | {format_number(metrics.get('pr_auc'))} |",
        (
            "| Brier score, uncalibrated | "
            f"{format_number(metrics.get('brier_score_uncalibrated'))} |"
        ),
        (
            "| Brier score, calibrated | "
            f"{format_number(metrics.get('brier_score_calibrated'))} |"
        ),
        (
            "| Log loss, uncalibrated | "
            f"{format_number(metrics.get('log_loss_uncalibrated'))} |"
        ),
        (
            "| Log loss, calibrated | "
            f"{format_number(metrics.get('log_loss_calibrated'))} |"
        ),
        "",
        "### Confusion Matrix",
        "",
        (
            "Rows are actual classes and columns are predicted classes. "
            "The order is non-default, then default."
        ),
        "",
        "| | Predicted non-default | Predicted default |",
        "|---|---:|---:|",
        (
            "| Actual non-default | "
            f"{metrics.get('true_negatives', 'N/A')} | "
            f"{metrics.get('false_positives', 'N/A')} |"
        ),
        (
            "| Actual default | "
            f"{metrics.get('false_negatives', 'N/A')} | "
            f"{metrics.get('true_positives', 'N/A')} |"
        ),
        "",
        (
            "The calibrated Brier score and log loss are lower than "
            "their uncalibrated counterparts in the supplied evaluation. "
            "This indicates improved probability scoring on this test set, "
            "not perfect calibration for every subgroup."
        ),
        "",
        "### Validation and Threshold Methodology",
        "",
        (
            "- Cross-validation: "
            f"{summary['cross_validation_method']}."
        ),
        (
            "- Cross-validation folds: "
            f"{summary['cross_validation_folds']}."
        ),
        f"- Calibration method: {summary['calibration_method']}.",
        (
            "- Calibration used out-of-fold training predictions. "
            "The held-out test set was not used for model fitting, "
            "calibration or threshold selection."
        ),
        "",
        "## 3. Global SHAP Feature Importance",
        "",
        (
            "Features are ranked by mean absolute SHAP value "
            "in the explanation sample."
        ),
        "",
        markdown_table(importance_table),
        "",
        (
            "Mean absolute SHAP measures average contribution magnitude. "
            "It does not show a universal positive or negative effect "
            "and does not establish causality."
        ),
        "",
        (
            "SHAP values explain the XGBoost raw margin (log-odds), "
            "not the final Platt-calibrated probability."
        ),
        "",
        (
            f"The SHAP analysis used "
            f"{shap_data.get('explained_records', 'N/A')} records."
        ),
        "",
        "## 4. SHAP Interaction Analysis",
        "",
        "The strongest feature interaction pairs are:",
        "",
        markdown_table(pair_table),
        "",
        "### Features with the Largest Overall Interaction Contribution",
        "",
        markdown_table(feature_table),
        "",
        (
            "The leading interaction combines repayment status with "
            "an engineered payment-to-bill ratio. Other prominent pairs "
            "involve bill balances, credit utilization and repayment delays."
        ),
        "",
        (
            "Interaction values describe fitted model behaviour. "
            "They are not causal effects."
        ),
        "",
        (
            f"The interaction analysis used "
            f"{interaction_data.get('explained_records', 'N/A')} records "
            "and "
            f"{interaction_data.get('transformed_feature_count', 'N/A')} "
            "transformed features."
        ),
        "",
        "## 5. Individual Prediction Explanation",
        "",
        "The SHAP analysis includes one illustrative test-record explanation.",
        "",
        "| Field | Value |",
        "|---|---|",
        (
            "| Original test-row index | "
            f"{individual.get('original_test_row_index', 'N/A')} |"
        ),
        (
            "| Actual class | "
            f"{individual.get('actual_target_label', 'N/A')} |"
        ),
        (
            "| Predicted class | "
            f"{individual.get('predicted_class_label', 'N/A')} |"
        ),
        (
            "| Raw model probability | "
            f"{format_percent(individual.get('raw_model_probability'))} |"
        ),
        (
            "| Calibrated default probability | "
            f"{format_percent(individual.get('calibrated_default_probability'))} |"
        ),
        (
            "| Classification threshold | "
            f"{individual.get('classification_threshold', 'N/A')} |"
        ),
        "",
        "### Features Pushing the Raw Model Output Toward Default",
        "",
        markdown_table(positive_table),
        "",
        "### Features Pushing the Raw Model Output Toward Non-Default",
        "",
        markdown_table(negative_table),
        "",
        (
            "These SHAP contributions explain the raw XGBoost margin. "
            "The calibrated probability is produced separately through "
            "Platt scaling. They describe model behaviour for one record "
            "and are not causal reasons for an individual's outcome."
        ),
        "",
        "## 6. Fairness and Sensitive-Feature Impact",
        "",
        (
            "The fairness audit used the held-out test set and "
            f"classification threshold {summary['fairness_threshold']:.2f}."
        ),
        "",
        "### Group-Level Performance",
        "",
        markdown_table(fairness_table),
        "",
        "### Observed Disparity Summary",
        "",
        markdown_table(disparity_table),
        "",
        "### SEX Group Gaps",
        "",
        (
            "- Positive prediction rate gap: "
            f"{format_percent(gaps['SEX_positive_prediction_rate_gap'])}"
        ),
        f"- True positive rate gap: {format_percent(gaps['SEX_TPR_gap'])}",
        f"- False positive rate gap: {format_percent(gaps['SEX_FPR_gap'])}",
        "",
        (
            "These are descriptive differences on this test sample. "
            "They do not independently prove unfair treatment. "
            "Group codes are retained without assigning labels "
            "that are not verified by the source documentation."
        ),
        "",
        "### Intersectional Analysis",
        "",
        (
            f"Only SEX × MARRIAGE groups with at least {MIN_GROUP_SIZE} "
            "test records are shown."
        ),
        "",
        markdown_table(intersectional_table),
        "",
        (
            "Groups excluded for insufficient support: "
            f"{summary['intersectional_groups_excluded']}."
        ),
        "",
        (
            "Small groups may have unstable performance estimates. "
            "Larger and more representative evaluation samples are "
            "needed for stronger conclusions."
        ),
        "",
        "## 7. Limitations and Responsible Use",
        "",
        (
            "1. **Historical data:** The dataset may not represent "
            "current lending populations or market conditions."
        ),
        (
            "2. **Predictive, not causal:** SHAP and interaction values "
            "explain model behaviour, not causal relationships."
        ),
        (
            "3. **Raw-margin explanations:** SHAP values explain the "
            "XGBoost raw margin, not calibrated probabilities."
        ),
        (
            "4. **Group disparities:** Differences require investigation. "
            "No single fairness metric establishes fairness."
        ),
        (
            "5. **Small groups:** Small demographic groups can produce "
            "unstable estimates."
        ),
        (
            "6. **Sensitive attributes:** SEX and MARRIAGE require "
            "careful governance review. Removing them does not "
            "automatically remove proxy information."
        ),
        (
            "7. **External validation:** A more recent and representative "
            "dataset is required before real-world deployment."
        ),
        (
            "8. **Human oversight:** This is a portfolio demonstration, "
            "not a production credit-decision system or a substitute "
            "for regulatory and model-risk review."
        ),
        "",
        "## 8. Conclusion",
        "",
        (
            "The final tuned and calibrated XGBoost model demonstrates "
            "useful predictive performance on the held-out test set."
        ),
        "",
        (
            "SHAP analysis identifies repayment status, repayment delays, "
            "bill balances and credit utilization as influential features."
        ),
        "",
        (
            "Interaction analysis highlights combinations of repayment "
            "behaviour and payment/balance features."
        ),
        "",
        (
            "The fairness audit identifies group-level differences that "
            "warrant further investigation and responsible governance."
        ),
        "",
        (
            "These findings are model diagnostics on historical data, "
            "not proof of causation or legal fairness."
        ),
        "",
        "---",
        "",
        "## Source Reports",
        "",
        "- `reports/final_model_evaluation.json`",
        "- `reports/shap_analysis_report.json`",
        "- `reports/shap_global_feature_importance.csv`",
        "- `reports/shap_interaction_report.json`",
        "- `reports/fairness_analysis_report.json`",
        "",
        (
            "This report uses existing outputs. It does not retrain, "
            "recalibrate or modify the model or test dataset."
        ),
    ]

    return "\n".join(report)


def build_report() -> dict:
    """Load source reports and generate consolidated outputs."""
    check_required_files()

    print("\nLoading source reports...")

    shap_data = load_json(SHAP_REPORT)
    interaction_data = load_json(INTERACTION_REPORT)
    fairness_data = load_json(FAIRNESS_REPORT)
    evaluation_data = load_json(FINAL_EVALUATION)

    importance_df = pd.read_csv(SHAP_IMPORTANCE)

    metrics = evaluation_data.get("test_metrics", {})
    individual = shap_data.get("individual_explanation", {})

    if not metrics:
        raise ValueError("Final model test metrics are missing.")
    if not individual:
        raise ValueError("Individual SHAP explanation is missing.")

    top_features, importance_table = prepare_importance_table(
        importance_df
    )

    pair_table, feature_table = prepare_interaction_tables(
        interaction_data
    )
    interaction_pairs = interaction_data["top_interaction_pairs"]

    (
        fairness_groups,
        fairness_table,
        disparity_table,
        intersectional_table,
        excluded_count,
    ) = prepare_fairness_tables(fairness_data)

    positive_table = prepare_individual_table(
        individual.get("top_positive_features", [])
    )
    negative_table = prepare_individual_table(
        individual.get("top_negative_features", [])
    )

    threshold = metrics.get(
        "threshold",
        evaluation_data.get("default_threshold"),
    )
    if threshold is None:
        threshold = 0.25

    fairness_threshold = float(
        fairness_data.get("classification_threshold", threshold)
    )

    sex_groups = fairness_groups[
        fairness_groups["sensitive_feature"] == "SEX"
    ]

    fairness_gaps = {
        "SEX_positive_prediction_rate_gap": calculate_group_gap(
            sex_groups,
            "positive_prediction_rate",
        ),
        "SEX_TPR_gap": calculate_group_gap(
            sex_groups,
            "recall_tpr",
        ),
        "SEX_FPR_gap": calculate_group_gap(
            sex_groups,
            "false_positive_rate",
        ),
    }

    summary = {
        "project": "Credit Risk and Loan Default Prediction",
        "dataset": evaluation_data.get(
            "dataset",
            "UCI Default of Credit Card Clients",
        ),
        "model": evaluation_data.get(
            "model",
            "Final tuned XGBoost with Platt scaling",
        ),
        "training_rows": evaluation_data.get("training_rows"),
        "test_rows": evaluation_data.get(
            "test_rows",
            fairness_data.get("test_records"),
        ),
        "feature_count": evaluation_data.get("feature_count"),
        "classification_threshold": threshold,
        "fairness_threshold": fairness_threshold,
        "test_metrics": metrics,
        "top_global_shap_features": (
            top_features.head(20).to_dict(orient="records")
        ),
        "top_shap_interaction_pairs": interaction_pairs[:10],
        "top_interacting_features": interaction_data.get(
            "top_interacting_features",
            [],
        )[:10],
        "fairness_group_metrics": fairness_data.get(
            "group_metrics",
            [],
        ),
        "fairness_disparity_summary": fairness_data.get(
            "disparity_summary",
            [],
        ),
        "intersectional_minimum_support": MIN_GROUP_SIZE,
        "intersectional_groups_excluded": excluded_count,
        "fairness_gaps": fairness_gaps,
        "individual_explanation": individual,
        "cross_validation_method": evaluation_data.get(
            "cross_validation", {}
        ).get("method", "Not specified"),
        "cross_validation_folds": evaluation_data.get(
            "cross_validation", {}
        ).get("folds", "Not specified"),
        "calibration_method": evaluation_data.get(
            "calibration_method",
            "Not specified",
        ),
        "limitations": [
            "SHAP values explain model output, not causation.",
            "SHAP values explain the raw XGBoost margin.",
            "Fairness gaps are descriptive comparisons.",
            "Small groups may have unstable estimates.",
            "External validation is required before real-world use.",
            "This is not a legal compliance assessment.",
        ],
    }

    markdown = build_markdown_report(
        summary=summary,
        shap_data=shap_data,
        interaction_data=interaction_data,
        fairness_data=fairness_data,
        metrics=metrics,
        individual=individual,
        importance_table=importance_table,
        pair_table=pair_table,
        feature_table=feature_table,
        fairness_table=fairness_table,
        disparity_table=disparity_table,
        intersectional_table=intersectional_table,
        positive_table=positive_table,
        negative_table=negative_table,
    )

    OUTPUT_MD.write_text(markdown, encoding="utf-8")

    OUTPUT_JSON.write_text(
        json.dumps(
            json_safe(summary),
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("MODEL EXPLAINABILITY AND FAIRNESS REPORT GENERATED")
    print("=" * 65)

    print(f"\nMarkdown report:\n{OUTPUT_MD}")
    print(f"\nJSON summary:\n{OUTPUT_JSON}")

    print(
        "\nTop global SHAP feature: "
        f"{top_features.iloc[0]['feature']}"
    )

    print(
        "\nTop SHAP interaction: "
        f"{interaction_pairs[0]['feature_1']} x "
        f"{interaction_pairs[0]['feature_2']}"
    )

    print(
        "\nSEX positive prediction rate gap: "
        f"{format_percent(fairness_gaps['SEX_positive_prediction_rate_gap'])}"
    )

    print(f"\nIntersectional groups excluded: {excluded_count}")

    return summary


def main() -> None:
    build_report()


if __name__ == "__main__":
    main()
