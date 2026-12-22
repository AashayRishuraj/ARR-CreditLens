
"""Compare Logistic Regression, Random Forest and XGBoost."""

from pathlib import Path
import json

import pandas as pd


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports"

RESULT_FILES = {
    "Logistic Regression": (
        REPORT_DIR / "logistic_regression_results.json"
    ),
    "Random Forest": (
        REPORT_DIR / "random_forest_results.json"
    ),
    "XGBoost": (
        REPORT_DIR / "xgboost_results.json"
    ),
}

CSV_OUTPUT = REPORT_DIR / "model_comparison.csv"
JSON_OUTPUT = REPORT_DIR / "model_comparison.json"


# =========================================================
# 2. LOAD RESULTS
# =========================================================

def load_results():

    all_results = {}

    for model_name, file_path in RESULT_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Results file not found: {file_path}"
            )

        with file_path.open("r", encoding="utf-8") as file:
            all_results[model_name] = json.load(file)

    return all_results


# =========================================================
# 3. BUILD COMPARISON TABLE
# =========================================================

def build_comparison(all_results):

    records = []

    for model_name, configurations in all_results.items():

        for configuration, result in configurations.items():

            cv = result["cross_validation"]
            test = result["test_evaluation"]

            records.append({
                "model": model_name,
                "feature_configuration": configuration,
                "features": result["feature_count"],
                "cv_roc_auc": cv["roc_auc"]["mean"],
                "cv_pr_auc": cv["pr_auc"]["mean"],
                "cv_f1": cv["f1"]["mean"],
                "test_accuracy": test["accuracy"],
                "test_precision": test["precision"],
                "test_recall": test["recall"],
                "test_f1": test["f1"],
                "test_roc_auc": test["roc_auc"],
                "test_pr_auc": test["pr_auc"],
            })

    comparison_df = pd.DataFrame(records)

    comparison_df = comparison_df.sort_values(
        by="test_roc_auc",
        ascending=False,
    ).reset_index(drop=True)

    return comparison_df


# =========================================================
# 4. SAVE COMPARISON REPORT
# =========================================================

def save_comparison(comparison_df):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(
        CSV_OUTPUT,
        index=False,
    )

    JSON_OUTPUT.write_text(
        json.dumps(
            comparison_df.to_dict(orient="records"),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nComparison CSV saved:")
    print(CSV_OUTPUT)

    print("\nComparison JSON saved:")
    print(JSON_OUTPUT)


# =========================================================
# 5. DISPLAY RESULTS
# =========================================================

def display_comparison(comparison_df):

    display_columns = [
        "model",
        "feature_configuration",
        "cv_roc_auc",
        "cv_pr_auc",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
    ]

    print("\n" + "=" * 100)
    print("BASELINE MODEL COMPARISON")
    print("=" * 100)

    print(
        comparison_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    best_model = comparison_df.iloc[0]

    print("\nCurrent highest test ROC-AUC:")
    print("Model:", best_model["model"])
    print("Features:", best_model["feature_configuration"])
    print(f"ROC-AUC: {best_model['test_roc_auc']:.4f}")
    print(f"PR-AUC: {best_model['test_pr_auc']:.4f}")


# =========================================================
# 6. MAIN EXECUTION
# =========================================================

def main():

    print("\nLoading model evaluation results...")

    all_results = load_results()

    print("All three model reports loaded.")

    comparison_df = build_comparison(all_results)

    save_comparison(comparison_df)

    display_comparison(comparison_df)

    print("\nModel comparison completed successfully.")

    return comparison_df


if __name__ == "__main__":
    main()
