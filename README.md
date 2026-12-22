# Credit Risk & Loan Default Prediction System

An end-to-end educational portfolio project that estimates the probability of credit-card payment default using the UCI Default of Credit Card Clients dataset. This is not a real-world lending decision engine.

## Project status

Phase 1: project scaffold and data acquisition setup.

## Dataset

See [DATASET_CARD.md](DATASET_CARD.md) for provenance, licence, limitations and attribution.

- Source: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- Target: `default.payment.next.month` (0 = no default, 1 = default)
- Dataset observations and licence details will be recorded from the retrieved source before modelling.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download and inspect data

```bash
python -m src.data.download_data
python -m src.data.preprocessing
```

## Planned pipeline

1. Data understanding and EDA
2. Statistical analysis and feature engineering
3. Model training and comparison
4. Evaluation, calibration and threshold analysis
5. SHAP explainability
6. Streamlit application
7. Tests, documentation and deployment

## Responsible-use note

The dataset is historical and the project is for education and portfolio demonstration. Predictions must not be used to approve, reject, price, or otherwise make decisions about real applicants. The dataset may contain demographic attributes and historical biases; model outputs are not causal explanations or proof of creditworthiness.
