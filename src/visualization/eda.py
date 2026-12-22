
"""Exploratory Data Analysis for the UCI credit default dataset."""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import (
    kruskal,
    mannwhitneyu,
    spearmanr,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "credit_default_cleaned.csv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "default.payment.next.month"

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------

def load_data() -> pd.DataFrame:
    """Load and validate the cleaned dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Target column {TARGET!r} not found.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    return df


# ---------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------

def save_figure(filename: str) -> None:
    """Save and close the current Matplotlib figure."""

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def safe_float(value):
    """Convert numerical results into JSON-compatible values."""

    if pd.isna(value) or not np.isfinite(value):
        return None

    return float(value)


# ---------------------------------------------------------
# 4. Dataset overview
# ---------------------------------------------------------

def generate_overview(df: pd.DataFrame) -> dict:
    """Generate basic dataset statistics."""

    target_counts = (
        df[TARGET]
        .value_counts()
        .sort_index()
    )

    target_percentages = (
        df[TARGET]
        .value_counts(normalize=True)
        .sort_index() * 100
    )

    return {
        "dataset_shape": [
            int(df.shape[0]),
            int(df.shape[1]),
        ],
        "feature_count": int(df.shape[1] - 1),
        "missing_values_total": int(df.isna().sum().sum()),
        "target_distribution": {
            str(k): int(v)
            for k, v in target_counts.items()
        },
        "target_percentage": {
            str(k): round(float(v), 2)
            for k, v in target_percentages.items()
        },
        "default_rate": round(
            float(df[TARGET].mean()), 4
        ),
        "duplicate_rows": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------
# 5. Univariate analysis
# ---------------------------------------------------------

def plot_target_distribution(df: pd.DataFrame) -> None:
    """Plot target class distribution."""

    plt.figure(figsize=(8, 5))

    ax = sns.countplot(
        data=df,
        x=TARGET,
        hue=TARGET,
        legend=False,
    )

    ax.set_title("Customer Default Distribution")
    ax.set_xlabel("Default Status (0 = No, 1 = Yes)")
    ax.set_ylabel("Number of Customers")

    save_figure("01_target_distribution.png")


def plot_age_distribution(df: pd.DataFrame) -> None:
    """Plot customer age distribution."""

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="AGE",
        bins=25,
        kde=True,
    )

    plt.title("Customer Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Customers")

    save_figure("02_age_distribution.png")


def plot_credit_limit_distribution(df: pd.DataFrame) -> None:
    """Plot credit limit distribution."""

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="LIMIT_BAL",
        bins=40,
        kde=True,
    )

    plt.title("Credit Limit Distribution")
    plt.xlabel("Credit Limit (NT$)")
    plt.ylabel("Number of Customers")

    save_figure("03_credit_limit_distribution.png")


# ---------------------------------------------------------
# 6. Bivariate analysis
# ---------------------------------------------------------

def plot_age_by_default(df: pd.DataFrame) -> None:
    """Compare age distributions by default status."""

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x=TARGET,
        y="AGE",
        hue=TARGET,
        legend=False,
    )

    plt.title("Customer Age by Default Status")
    plt.xlabel("Default Status (0 = No, 1 = Yes)")
    plt.ylabel("Age")

    save_figure("04_age_by_default.png")


def plot_repayment_status(df: pd.DataFrame) -> None:
    """Compare default rates across September repayment codes."""

    repayment_rate = (
        df.groupby("PAY_0")[TARGET]
        .mean()
        .mul(100)
        .reset_index(name="default_rate")
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=repayment_rate,
        x="PAY_0",
        y="default_rate",
    )

    plt.title("Default Rate by September Repayment Status")
    plt.xlabel("Repayment Status (PAY_0)")
    plt.ylabel("Default Rate (%)")

    save_figure("05_default_rate_by_repayment_status.png")


def plot_credit_limit_by_default(df: pd.DataFrame) -> None:
    """Compare credit limits by default status."""

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x=TARGET,
        y="LIMIT_BAL",
        hue=TARGET,
        legend=False,
    )

    plt.title("Credit Limit by Default Status")
    plt.xlabel("Default Status (0 = No, 1 = Yes)")
    plt.ylabel("Credit Limit (NT$)")

    save_figure("06_credit_limit_by_default.png")


# ---------------------------------------------------------
# 7. Correlation analysis
# ---------------------------------------------------------

def plot_correlation_matrix(df: pd.DataFrame) -> None:
    """Plot Spearman correlation matrix."""

    numeric_df = df.select_dtypes(include=np.number)

    correlation = numeric_df.corr(method="spearman")

    plt.figure(figsize=(18, 14))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.3,
    )

    plt.title("Spearman Correlation Matrix")

    save_figure("07_correlation_matrix.png")


def calculate_target_correlations(df: pd.DataFrame) -> dict:
    """Calculate Spearman correlations with the target."""

    correlations = {}

    for column in df.columns:
        if column == TARGET:
            continue

        result = spearmanr(
            df[column],
            df[TARGET],
        )

        correlations[column] = {
            "spearman_correlation": safe_float(result.statistic),
            "p_value": safe_float(result.pvalue),
        }

    return correlations


# ---------------------------------------------------------
# 8. Statistical analysis
# ---------------------------------------------------------

def perform_statistical_tests(df: pd.DataFrame) -> dict:
    """Compare selected continuous variables across target groups."""

    variables = [
        "AGE",
        "LIMIT_BAL",
        "BILL_AMT1",
        "PAY_AMT1",
    ]

    results = {}

    group_0 = df[df[TARGET] == 0]
    group_1 = df[df[TARGET] == 1]

    for column in variables:

        values_0 = group_0[column].dropna()
        values_1 = group_1[column].dropna()

        if len(values_0) == 0 or len(values_1) == 0:
            continue

        mw_result = mannwhitneyu(
            values_0,
            values_1,
            alternative="two-sided",
        )

        kw_result = kruskal(
            values_0,
            values_1,
        )

        results[column] = {
            "non_default_median": safe_float(values_0.median()),
            "default_median": safe_float(values_1.median()),
            "mann_whitney_u_statistic": safe_float(mw_result.statistic),
            "mann_whitney_p_value": safe_float(mw_result.pvalue),
            "kruskal_statistic": safe_float(kw_result.statistic),
            "kruskal_p_value": safe_float(kw_result.pvalue),
        }

    return results


# ---------------------------------------------------------
# 9. Outlier investigation
# ---------------------------------------------------------

def investigate_outliers(df: pd.DataFrame) -> dict:
    """Calculate IQR-based outlier counts without removing records."""

    variables = [
        "LIMIT_BAL",
        "AGE",
        "BILL_AMT1",
        "BILL_AMT2",
        "PAY_AMT1",
        "PAY_AMT2",
    ]

    results = {}

    for column in variables:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (df[column] < lower_bound)
                | (df[column] > upper_bound)
            ).sum()
        )

        results[column] = {
            "lower_bound": safe_float(lower_bound),
            "upper_bound": safe_float(upper_bound),
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                outlier_count / len(df) * 100,
                2,
            ),
        }

    return results


# ---------------------------------------------------------
# 10. Generate complete EDA report
# ---------------------------------------------------------

def run_eda() -> None:
    """Execute all EDA analyses and save the report."""

    print("\nLoading processed dataset...")

    df = load_data()

    print(f"Dataset loaded successfully: {df.shape}")

    print("\nGenerating visualizations...")

    plot_target_distribution(df)
    plot_age_distribution(df)
    plot_credit_limit_distribution(df)
    plot_age_by_default(df)
    plot_repayment_status(df)
    plot_credit_limit_by_default(df)
    plot_correlation_matrix(df)

    print("\nPerforming statistical analysis...")

    report = {
        "dataset_overview": generate_overview(df),
        "target_correlations": calculate_target_correlations(df),
        "statistical_tests": perform_statistical_tests(df),
        "outlier_investigation": investigate_outliers(df),
        "methodology_notes": [
            "Spearman correlation measures monotonic association.",
            "Mann-Whitney U compares two independent distributions.",
            "Kruskal-Wallis is equivalent to a two-group rank-based comparison here.",
            "Statistical significance does not establish causation.",
            "IQR outliers are flagged for investigation, not automatically removed.",
            "P-values are exploratory and have not been adjusted for multiple testing.",
        ],
    }

    report_path = REPORT_DIR / "eda_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=int,
        ),
        encoding="utf-8",
    )

    print("\nEDA completed successfully.")

    print(f"Report saved: {report_path}")
    print(f"Figures saved: {FIGURE_DIR}")

    print("\nDataset overview:")

    print(
        json.dumps(
            report["dataset_overview"],
            indent=2,
        )
    )


if __name__ == "__main__":
    run_eda()
