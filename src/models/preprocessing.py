
"""Leakage-safe preprocessing pipelines for credit risk models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =========================================================
# 1. COLUMN CONFIGURATION
# =========================================================

CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
]


# =========================================================
# 2. VALIDATE INPUT FEATURES
# =========================================================

def validate_preprocessor(X):
    """Validate feature data before building preprocessing."""

    if X.empty:
        raise ValueError("Input feature dataset is empty.")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate feature column names detected.")

    if X.isnull().all().any():
        empty_columns = X.columns[X.isnull().all()].tolist()

        raise ValueError(
            f"Entirely missing feature columns detected: {empty_columns}"
        )

    unsupported_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    if unsupported_columns:
        raise ValueError(
            f"Non-numeric columns require investigation: "
            f"{unsupported_columns}"
        )

    return True


# =========================================================
# 3. BUILD PREPROCESSING PIPELINE
# =========================================================

def build_preprocessor(X, scale_numeric=False):
    """
    Build a preprocessing pipeline.

    Numerical features:
    - Median imputation
    - Optional standard scaling

    Categorical features:
    - Most frequent imputation
    - One-hot encoding

    Transformations are fitted only on training data
    when used inside a model pipeline.
    """

    validate_preprocessor(X)

    categorical_columns = [
        column
        for column in CATEGORICAL_COLUMNS
        if column in X.columns
    ]

    numerical_columns = [
        column
        for column in X.columns
        if column not in categorical_columns
    ]

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    transformers = [
        (
            "numerical",
            numerical_pipeline,
            numerical_columns,
        ),
    ]

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor


# =========================================================
# 4. MAIN EXECUTION
# =========================================================

if __name__ == "__main__":

    from src.models.prepare_data import main

    datasets = main()

    for dataset_name in ["original", "engineered"]:

        X_train = datasets[dataset_name]["X_train"]

        validate_preprocessor(X_train)

        scaled_preprocessor = build_preprocessor(
            X_train,
            scale_numeric=True,
        )

        unscaled_preprocessor = build_preprocessor(
            X_train,
            scale_numeric=False,
        )

        categorical_columns = [
            col for col in CATEGORICAL_COLUMNS
            if col in X_train.columns
        ]

        numerical_columns = [
            col for col in X_train.columns
            if col not in categorical_columns
        ]

        print(f"\n{dataset_name.upper()} DATASET")

        print("Total features:", X_train.shape[1])
        print("Categorical features:", categorical_columns)
        print("Numerical feature count:", len(numerical_columns))

        print("Scaled preprocessor: Created")
        print("Unscaled preprocessor: Created")

    print("\nPreprocessing configuration completed successfully.")
