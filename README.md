# CreditLens — Credit Risk Intelligence & Loan Default Prediction

\<p align="center">
&#x20; \<img src="frontend/public/creditlens-banner.png" alt="CreditLens — Credit Risk and Loan Default Prediction" width="100%">
\</p>

\<p align="center">
&#x20; An end-to-end machine learning platform for credit risk assessment, loan default probability prediction, model explainability and data-driven risk insights.
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">
&#x20; \<img src="[https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge&logo=xgboost&logoColor=white](https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge\&logo=xgboost\&logoColor=white)" alt="XGBoost">
&#x20; \<img src="[https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge\&logo=fastapi\&logoColor=white)" alt="FastAPI">
&#x20; \<img src="[https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=next.js&logoColor=white](https://img.shields.io/badge/Next.js-000000?style=for-the-badge\&logo=next.js\&logoColor=white)" alt="Next.js">
&#x20; \<img src="[https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge\&logo=typescript\&logoColor=white)" alt="TypeScript">
&#x20; \<img src="[https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=for-the-badge](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=for-the-badge)" alt="SHAP">
\</p>

---

## Overview

**CreditLens** is a full-stack data science and machine learning project designed to estimate the probability of credit-card payment default using historical customer and repayment information.

The platform combines data preprocessing, exploratory data analysis, statistical testing, feature engineering, machine learning, probability calibration, explainable AI and fairness analysis into an integrated application.

It provides an interactive dashboard and a REST API through which users can explore credit risk patterns, inspect model performance and generate individual risk predictions.

The project is developed as an educational and professional portfolio demonstration, not as a production lending decision system.

## Key Features

- **End-to-End Data Pipeline:** Data acquisition, validation, cleaning, preprocessing and feature engineering.
- **Exploratory Data Analysis:** Analysis of customer demographics, credit limits, repayment behaviour and default patterns.
- **Statistical Analysis:** Non-parametric hypothesis testing, correlation analysis and statistical comparisons.
- **Machine Learning:** Logistic Regression, Random Forest and XGBoost model development and comparison.
- **Hyperparameter Optimization:** RandomizedSearchCV with group-aware cross-validation.
- **Probability Calibration:** Platt Scaling to improve the reliability of predicted probabilities.
- **Threshold Optimization:** Evaluation of classification performance at different decision thresholds.
- **Explainable AI:** Global and individual SHAP explanations and feature interaction analysis.
- **Fairness Analysis:** Examination of model performance and prediction disparities across demographic groups.
- **Interactive Dashboard:** A dark-themed Next.js dashboard with six analytical sections.
- **REST API:** FastAPI endpoints for model health checks and individual credit risk predictions.

## Dashboard

CreditLens includes six interactive dashboard sections:

| Section            | Description                                                                    |
| ------------------ | ------------------------------------------------------------------------------ |
| Overview           | Key project metrics, credit risk distribution and model insights.              |
| Risk Assessment    | Interactive customer input form and individual default probability prediction. |
| Customer Analytics | Customer characteristics, repayment patterns and credit behaviour.             |
| Model Performance  | Model evaluation, classification metrics and calibration results.              |
| Explainability     | SHAP-based feature importance and model interpretation.                        |
| Dataset Explorer   | Dataset characteristics, distributions and analytical insights.                |

## Machine Learning Performance

The final model is an optimized XGBoost classifier with Platt probability calibration.

### Final Test Set Results

| Metric                   | Result |
| ------------------------ | -----: |
| Accuracy                 | 78.17% |
| Precision                | 50.53% |
| Recall                   | 61.42% |
| F1-Score                 | 55.44% |
| Balanced Accuracy        | 72.17% |
| ROC-AUC                  | 79.36% |
| PR-AUC                   | 56.57% |
| Brier Score (Calibrated) | 0.1327 |
| Log Loss (Calibrated)    | 0.4220 |

**Model configuration:**

- Algorithm: XGBoost
- Probability calibration: Platt Scaling
- Classification threshold: 0.25
- Training observations: 24,000
- Test observations: 6,000
- Engineered predictors: 42

The training and test split uses group-aware separation to prevent identical feature profiles from crossing between the two sets.

The reported test metrics are based on the held-out test set. The selected threshold is an analytical classification threshold, not a lending approval cutoff.

### Model Explainability

SHAP (SHapley Additive exPlanations) is used to interpret the model's predictions.

Key analytical components include:

- Global feature importance.
- SHAP summary and beeswarm analysis.
- Individual prediction waterfall explanations.
- Feature dependence analysis.
- SHAP interaction analysis.

The analysis identifies repayment behaviour, delayed payment patterns and credit-related variables as important contributors to model predictions.

SHAP values describe the model's output contributions; they do not establish causal relationships.

### Fairness Analysis

The project also investigates potential prediction disparities across demographic groups.

The analysis includes:

- Positive prediction rates.
- Observed default rates.
- Recall / true positive rates.
- False positive rates.
- Intersectional group analysis.

These results are descriptive assessments of model behaviour and should not be interpreted as proof of legal fairness or the absence of discrimination.

## Technology Stack

| Category             | Technologies                                         |
| -------------------- | ---------------------------------------------------- |
| Programming          | Python, TypeScript, SQL                              |
| Data Processing      | Pandas, NumPy, SciPy                                 |
| Machine Learning     | Scikit-learn, XGBoost                                |
| Model Explainability | SHAP                                                 |
| Statistical Analysis | Mann-Whitney U, Kruskal-Wallis, Spearman Correlation |
| Backend              | FastAPI, Uvicorn, Pydantic                           |
| Frontend             | Next.js, React, TypeScript                           |
| Styling              | Tailwind CSS                                         |
| Visualization        | Recharts, Matplotlib                                 |
| Testing              | Pytest, ESLint                                       |
| Version Control      | Git, GitHub                                          |

## Dataset

**UCI Default of Credit Card Clients**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

Dataset DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H)

Dataset characteristics:

- 30,000 observations.
- 23 original predictor variables.
- One binary target variable.
- Historical credit-card customer information from Taiwan.
- Target: `default.payment.next.month`.

Target interpretation:

| Value | Meaning    |
| ----- | ---------- |
| 0     | No default |
| 1     | Default    |

The dataset contains customer demographic information, credit limits, repayment status, bill amounts and previous payment amounts.

The dataset is distributed under the **CC BY 4.0** licence. Refer to [DATASET_CARD.md](DATASET_CARD.md) for provenance, attribution, licensing and data limitations.

The raw and processed datasets are intentionally excluded from this GitHub repository. They can be recreated using the project's data acquisition and preprocessing scripts.

## Project Architecture

```text
CreditLens/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   └── app/
│   │       ├── globals.css
│   │       ├── layout.tsx
│   │       └── page.tsx
│   ├── package.json
│   └── next.config.ts
│
├── models/
│   └── final_credit_risk_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   ├── final_model_evaluation.json
│   ├── model_explainability_fairness_report.md
│   └── model_explainability_fairness_summary.json
│
├── src/
│   ├── data/
│   ├── explainability/
│   ├── features/
│   ├── models/
│   └── visualization/
│
├── tests/
│
├── DATASET_CARD.md
├── LICENSE
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AashayRishuraj/ARR-CreditLens.git
cd ARR-CreditLens
```

### 2. Set Up the Python Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download and Prepare the Dataset

Download the UCI dataset:

```bash
python -m src.data.download_data
```

Run data preprocessing:

```bash
python -m src.data.preprocessing
```

The data pipeline generates the local raw and processed data files required for the analytical workflow.

### 4. Start the Backend API

From the project root:

```bash
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Backend API:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

### 5. Start the Frontend

Open a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:3000
```

The backend must be running and the frontend API configuration must point to the backend address for prediction requests to work.

## API Endpoints

| Method | Endpoint   | Description                                      |
| ------ | ---------- | ------------------------------------------------ |
| GET    | `/`        | API information                                  |
| GET    | `/health`  | Model and API health status                      |
| POST   | `/predict` | Generate an individual credit default prediction |

The prediction response includes:

- Predicted class.
- Calibrated default probability.
- Classification threshold.
- Raw model probability.
- Calibration method.
- Model type.
- Responsible-use disclaimer.

## Testing

Run backend tests from the project root:

```bash
pytest
```

Run frontend lint checks:

```bash
cd frontend
npm run lint
```

Create a production frontend build:

```bash
npm run build
```

## Model Artifacts and Reports

The repository includes the final prediction model:

`models/final_credit_risk_model.joblib`

Supporting model artifacts and analytical outputs are stored under `models/` and `reports/`.

The two large intermediate Random Forest model artifacts are excluded from GitHub to keep the repository lightweight. The final API uses the saved final XGBoost model bundle.

Important analytical reports include:

- `reports/final_model_evaluation.json`
- `reports/model_comparison.json`
- `reports/threshold_optimization_results.json`
- `reports/model_explainability_fairness_report.md`
- `reports/model_explainability_fairness_summary.json`

## Limitations and Responsible Use

CreditLens is an educational and portfolio project.

- The dataset represents historical credit-card customer behaviour and may not reflect current lending populations.
- Historical data can contain biases and demographic disparities.
- Model predictions are estimates based on learned statistical patterns, not certainties.
- Probability calibration does not guarantee accurate predictions for every population or future time period.
- SHAP explanations describe model behaviour and do not establish causality.
- Fairness analysis is limited by the available dataset, group sizes and selected metrics.
- The model has not been validated or approved for real-world lending use.

**CreditLens must not be used to approve, reject, price or otherwise make decisions about real loan applicants.**

## Author

**Aashay Rishuraj**

- GitHub: [@AashayRishuraj](https://github.com/AashayRishuraj)
- LinkedIn: [Aashay Rishuraj](https://www.linkedin.com/in/aashay-rishuraj/)
- Instagram: [@ig_aashay.arr](https://www.instagram.com/ig_aashay.arr/)

---

\<p align="center">   Built with Python, Machine Learning and a passion for data-driven problem solving. \</p>

\<p align="center">   \<strong>CreditLens — Turning Credit Data into Explainable Risk Insights.\</strong> \</p>
