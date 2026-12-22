"""FastAPI backend for the CreditLens application."""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.features.engineering import create_features


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "final_credit_risk_model.joblib"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("creditlens")

app = FastAPI(
    title="CreditLens API",
    description=(
        "Credit risk prediction API using a calibrated "
        "XGBoost model."
    ),
    version="1.0.0",
)


# ============================================================
# 2. CORS CONFIGURATION
# ============================================================

allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

frontend_origin = os.getenv("FRONTEND_ORIGIN")

if frontend_origin:
    allowed_origins.append(frontend_origin.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

logger.info("CORS allowed origins: %s", allowed_origins)


# ============================================================
# 3. INPUT SCHEMA
# ============================================================

class CustomerInput(BaseModel):
    """Original 23 customer features required by the model."""

    LIMIT_BAL: float = Field(description="Credit limit in NT$")
    SEX: float
    EDUCATION: float
    MARRIAGE: float
    AGE: float

    PAY_0: float
    PAY_2: float
    PAY_3: float
    PAY_4: float
    PAY_5: float
    PAY_6: float

    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float

    @field_validator("*")
    @classmethod
    def validate_finite_values(cls, value):
        if not np.isfinite(value):
            raise ValueError(
                "All values must be finite numbers."
            )
        return value


# ============================================================
# 4. LOAD MODEL BUNDLE
# ============================================================

def load_model_bundle():
    """Load the final trained model and calibration components."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "calibrator",
        "threshold",
        "feature_columns",
        "target_column",
    }

    if not isinstance(bundle, dict):
        raise TypeError("Invalid model bundle format.")

    missing = required_keys - set(bundle.keys())

    if missing:
        raise ValueError(
            f"Model bundle is missing keys: {sorted(missing)}"
        )

    return bundle


try:
    MODEL_BUNDLE = load_model_bundle()

    MODEL = MODEL_BUNDLE["model"]
    CALIBRATOR = MODEL_BUNDLE["calibrator"]
    THRESHOLD = float(MODEL_BUNDLE["threshold"])
    FEATURE_COLUMNS = MODEL_BUNDLE["feature_columns"]

    logger.info("CreditLens model loaded successfully.")
    logger.info("Model threshold: %.2f", THRESHOLD)
    logger.info(
        "Expected features: %d",
        len(FEATURE_COLUMNS),
    )

except Exception:
    logger.exception("Unable to load the model bundle.")
    raise


# ============================================================
# 5. MODEL PREDICTION
# ============================================================

def predict_customer(customer_data: dict):
    """Engineer features and generate a calibrated prediction."""

    try:
        raw_df = pd.DataFrame([customer_data])

        # Generate the same engineered features used in training.
        engineered_df = create_features(raw_df)

        # Ensure the model receives the exact expected columns.
        missing_columns = (
            set(FEATURE_COLUMNS) - set(engineered_df.columns)
        )

        if missing_columns:
            raise ValueError(
                "Missing engineered features: "
                f"{sorted(missing_columns)}"
            )

        model_input = engineered_df[FEATURE_COLUMNS]

        # Generate the uncalibrated model probability.
        raw_probability = float(
            MODEL.predict_proba(model_input)[0, 1]
        )

        # Apply the same Platt calibration used during evaluation.
        clipped_probability = np.clip(
            raw_probability,
            1e-7,
            1 - 1e-7,
        )

        log_odds = np.log(
            clipped_probability / (1 - clipped_probability)
        )

        calibrated_probability = float(
            CALIBRATOR.predict_proba(
                np.array([[log_odds]])
            )[0, 1]
        )

        # Apply the saved classification threshold.
        prediction = int(
            calibrated_probability >= THRESHOLD
        )

        return {
            "prediction": prediction,
            "prediction_label": (
                "Default" if prediction == 1 else "Non-default"
            ),
            "default_probability": calibrated_probability,
            "default_probability_percentage": round(
                calibrated_probability * 100,
                2,
            ),
            "threshold": THRESHOLD,
            "threshold_percentage": THRESHOLD * 100,
            "raw_model_probability": raw_probability,
            "calibration_method": "Platt Scaling",
            "model_type": "XGBoost",
        }

    except Exception as exc:
        logger.exception("Prediction failed.")
        raise ValueError(str(exc)) from exc


# ============================================================
# 6. API ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "application": "CreditLens",
        "description": "Credit Risk Intelligence Platform",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "calibrator_loaded": CALIBRATOR is not None,
        "threshold": THRESHOLD,
        "feature_count": len(FEATURE_COLUMNS),
    }


@app.post("/predict")
def predict(customer: CustomerInput):
    """Return a calibrated credit default prediction."""

    try:
        result = predict_customer(
            customer.model_dump()
        )

        return {
            "success": True,
            "data": result,
            "disclaimer": (
                "This prediction is an analytical model output, "
                "not a credit approval or rejection decision."
            ),
        }

    except Exception:
        logger.exception("Prediction endpoint error.")

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed.",
        )
