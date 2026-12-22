# Credit Risk and Loan Default Prediction

## Model Explainability and Fairness Interpretation Report

**Dataset:** UCI Default of Credit Card Clients

**Model:** Final Tuned XGBoost with Platt Scaling

**Training records:** 24000

**Held-out test records:** 6000

**Predictor count:** 42

**Classification threshold:** 0.25

---

## 1. Executive Summary

The final model is a tuned XGBoost classifier with Platt probability calibration.

It was evaluated on a held-out test set.

- Accuracy: 78.17%
- Precision: 50.53%
- Recall: 61.42%
- F1 score: 0.5544
- ROC-AUC: 0.7936
- PR-AUC: 0.5657

The most influential global SHAP feature was **numerical__PAY_0**.

The strongest SHAP interaction was **numerical__PAY_0 × numerical__PAYMENT_TO_BILL_RATIO**.

Fairness analysis identified measurable group-level differences. These are descriptive findings, not proof of discrimination or causality.

## 2. Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 78.17% |
| Precision | 50.53% |
| Recall | 61.42% |
| F1 score | 0.5544 |
| Balanced accuracy | 72.17% |
| ROC-AUC | 0.7936 |
| PR-AUC | 0.5657 |
| Brier score, uncalibrated | 0.1442 |
| Brier score, calibrated | 0.1327 |
| Log loss, uncalibrated | 0.4549 |
| Log loss, calibrated | 0.4220 |

### Confusion Matrix

Rows are actual classes and columns are predicted classes. The order is non-default, then default.

| | Predicted non-default | Predicted default |
|---|---:|---:|
| Actual non-default | 3875 | 798 |
| Actual default | 512 | 815 |

The calibrated Brier score and log loss are lower than their uncalibrated counterparts in the supplied evaluation. This indicates improved probability scoring on this test set, not perfect calibration for every subgroup.

### Validation and Threshold Methodology

- Cross-validation: StratifiedGroupKFold.
- Cross-validation folds: 5.
- Calibration method: Platt Scaling.
- Calibration used out-of-fold training predictions. The held-out test set was not used for model fitting, calibration or threshold selection.

## 3. Global SHAP Feature Importance

Features are ranked by mean absolute SHAP value in the explanation sample.

| Rank | Transformed feature | Mean |SHAP| | Importance |
| --- | --- | --- | --- |
| numerical__PAY_0 | 0.3448 | 16.71% | 1 |
| numerical__MAX_REPAYMENT_DELAY | 0.1586 | 7.68% | 2 |
| numerical__DELAYED_PAYMENT_MONTHS | 0.1279 | 6.20% | 3 |
| numerical__BILL_AMT1 | 0.1243 | 6.02% | 4 |
| numerical__LATEST_CREDIT_UTILIZATION | 0.1198 | 5.81% | 5 |
| numerical__LIMIT_BAL | 0.0926 | 4.49% | 6 |
| numerical__AVG_REPAYMENT_DELAY | 0.0840 | 4.07% | 7 |
| numerical__MIN_PAYMENT_AMOUNT | 0.0788 | 3.82% | 8 |
| numerical__AVERAGE_CREDIT_UTILIZATION | 0.0713 | 3.46% | 9 |
| numerical__BILL_AMOUNT_CHANGE | 0.0687 | 3.33% | 10 |
| numerical__PAY_AMT1 | 0.0662 | 3.21% | 11 |
| numerical__PAYMENT_TO_BILL_RATIO | 0.0636 | 3.08% | 12 |
| numerical__PAY_AMT2 | 0.0618 | 2.99% | 13 |
| numerical__TOTAL_REPAYMENT_DELAY | 0.0522 | 2.53% | 14 |
| numerical__TOTAL_PAYMENT_AMOUNT | 0.0478 | 2.31% | 15 |
| numerical__PAY_AMT4 | 0.0332 | 1.61% | 16 |
| numerical__AGE | 0.0322 | 1.56% | 17 |
| categorical__SEX_1 | 0.0312 | 1.51% | 18 |
| categorical__MARRIAGE_1 | 0.0277 | 1.34% | 19 |
| numerical__AVERAGE_PAYMENT_AMOUNT | 0.0277 | 1.34% | 20 |

Mean absolute SHAP measures average contribution magnitude. It does not show a universal positive or negative effect and does not establish causality.

SHAP values explain the XGBoost raw margin (log-odds), not the final Platt-calibrated probability.

The SHAP analysis used 2000 records.

## 4. SHAP Interaction Analysis

The strongest feature interaction pairs are:

| Rank | Feature 1 | Feature 2 | Mean absolute interaction |
| --- | --- | --- | --- |
| 1 | numerical__PAY_0 | numerical__PAYMENT_TO_BILL_RATIO | 0.0236 |
| 2 | numerical__BILL_AMT1 | numerical__AVERAGE_CREDIT_UTILIZATION | 0.0135 |
| 3 | numerical__PAY_0 | numerical__BILL_AMT1 | 0.0125 |
| 4 | numerical__MAX_REPAYMENT_DELAY | numerical__AVG_REPAYMENT_DELAY | 0.0120 |
| 5 | numerical__BILL_AMT1 | numerical__LATEST_CREDIT_UTILIZATION | 0.0117 |
| 6 | numerical__PAY_0 | numerical__DELAYED_PAYMENT_MONTHS | 0.0097 |
| 7 | numerical__MIN_PAYMENT_AMOUNT | numerical__AVERAGE_CREDIT_UTILIZATION | 0.0088 |
| 8 | numerical__DELAYED_PAYMENT_MONTHS | numerical__AVG_REPAYMENT_DELAY | 0.0088 |
| 9 | numerical__LIMIT_BAL | numerical__PAY_0 | 0.0080 |
| 10 | numerical__PAY_0 | numerical__LATEST_CREDIT_UTILIZATION | 0.0076 |

### Features with the Largest Overall Interaction Contribution

| Feature | Total interaction importance | Rank |
| --- | --- | --- |
| numerical__PAY_0 | 0.1333 | 1 |
| numerical__BILL_AMT1 | 0.0934 | 2 |
| numerical__LATEST_CREDIT_UTILIZATION | 0.0888 | 3 |
| numerical__MAX_REPAYMENT_DELAY | 0.0722 | 4 |
| numerical__LIMIT_BAL | 0.0663 | 5 |
| numerical__AVERAGE_CREDIT_UTILIZATION | 0.0647 | 6 |
| numerical__PAYMENT_TO_BILL_RATIO | 0.0613 | 7 |
| numerical__DELAYED_PAYMENT_MONTHS | 0.0588 | 8 |
| numerical__BILL_AMOUNT_CHANGE | 0.0586 | 9 |
| numerical__MIN_PAYMENT_AMOUNT | 0.0583 | 10 |

The leading interaction combines repayment status with an engineered payment-to-bill ratio. Other prominent pairs involve bill balances, credit utilization and repayment delays.

Interaction values describe fitted model behaviour. They are not causal effects.

The interaction analysis used 500 records and 52 transformed features.

## 5. Individual Prediction Explanation

The SHAP analysis includes one illustrative test-record explanation.

| Field | Value |
|---|---|
| Original test-row index | 8 |
| Actual class | Non-default |
| Predicted class | Non-default |
| Raw model probability | 23.94% |
| Calibrated default probability | 13.81% |
| Classification threshold | 0.25 |

### Features Pushing the Raw Model Output Toward Default

| Feature | SHAP value |
| --- | --- |
| numerical__LIMIT_BAL | 0.1308 |
| numerical__TOTAL_PAYMENT_AMOUNT | 0.0820 |
| numerical__PAY_AMT2 | 0.0751 |
| numerical__MIN_PAYMENT_AMOUNT | 0.0721 |
| numerical__AVERAGE_PAYMENT_AMOUNT | 0.0409 |

### Features Pushing the Raw Model Output Toward Non-Default

| Feature | SHAP value |
| --- | --- |
| numerical__PAY_0 | -0.3153 |
| numerical__MAX_REPAYMENT_DELAY | -0.1162 |
| numerical__DELAYED_PAYMENT_MONTHS | -0.0987 |
| numerical__LATEST_CREDIT_UTILIZATION | -0.0916 |
| numerical__BILL_AMOUNT_CHANGE | -0.0774 |

These SHAP contributions explain the raw XGBoost margin. The calibrated probability is produced separately through Platt scaling. They describe model behaviour for one record and are not causal reasons for an individual's outcome.

## 6. Fairness and Sensitive-Feature Impact

The fairness audit used the held-out test set and classification threshold 0.25.

### Group-Level Performance

| Sensitive feature | Group code | Sample count | Observed default rate | Positive prediction rate | Precision | Recall / TPR | False-positive rate | Brier score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SEX | 1 | 2355 | 24.08% | 31.97% | 49.14% | 65.26% | 21.42% | 0.1394 |
| SEX | 2 | 3645 | 20.85% | 23.59% | 51.74% | 58.55% | 14.38% | 0.1284 |
| MARRIAGE | 0 | 9 | 22.22% | 33.33% | 33.33% | 50.00% | 28.57% | 0.1592 |
| MARRIAGE | 1 | 2718 | 23.44% | 29.18% | 50.82% | 63.27% | 18.74% | 0.1367 |
| MARRIAGE | 2 | 3213 | 20.98% | 24.87% | 50.31% | 59.64% | 15.64% | 0.1291 |
| MARRIAGE | 3 | 60 | 23.33% | 30.00% | 50.00% | 64.29% | 19.57% | 0.1451 |

### Observed Disparity Summary

| Sensitive feature | Metric | Absolute difference | Minimum / maximum ratio |
| --- | --- | --- | --- |
| MARRIAGE | observed_default_rate | 0.0246 | 0.8951 |
| MARRIAGE | average_predicted_probability | 0.0307 | 0.8736 |
| MARRIAGE | positive_prediction_rate | 0.0847 | 0.7460 |
| MARRIAGE | accuracy | 0.1251 | 0.8420 |
| MARRIAGE | precision | 0.1749 | 0.6559 |
| MARRIAGE | recall_tpr | 0.1429 | 0.7778 |
| MARRIAGE | false_positive_rate | 0.1294 | 0.5473 |
| MARRIAGE | false_negative_rate | 0.1429 | 0.7143 |
| MARRIAGE | true_negative_rate | 0.1294 | 0.8467 |
| MARRIAGE | brier_score | 0.0301 | 0.8109 |
| SEX | observed_default_rate | 0.0323 | 0.8660 |
| SEX | average_predicted_probability | 0.0423 | 0.8286 |
| SEX | positive_prediction_rate | 0.0838 | 0.7379 |
| SEX | accuracy | 0.0460 | 0.9425 |
| SEX | precision | 0.0261 | 0.9496 |
| SEX | recall_tpr | 0.0670 | 0.8973 |
| SEX | false_positive_rate | 0.0704 | 0.6715 |
| SEX | false_negative_rate | 0.0670 | 0.8383 |
| SEX | true_negative_rate | 0.0704 | 0.9178 |
| SEX | brier_score | 0.0111 | 0.9207 |

### SEX Group Gaps

- Positive prediction rate gap: 8.38%
- True positive rate gap: 6.70%
- False positive rate gap: 7.04%

These are descriptive differences on this test sample. They do not independently prove unfair treatment. Group codes are retained without assigning labels that are not verified by the source documentation.

### Intersectional Analysis

Only SEX × MARRIAGE groups with at least 30 test records are shown.

| SEX code | MARRIAGE code | Sample count | Observed default rate | Positive prediction rate | Precision | Recall / TPR | False-positive rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1022 | 26.81% | 34.64% | 50.85% | 65.69% | 23.26% |
| 1 | 2 | 1312 | 21.80% | 30.03% | 47.46% | 65.38% | 20.18% |
| 2 | 1 | 1696 | 21.40% | 25.88% | 50.80% | 61.43% | 16.20% |
| 2 | 2 | 1901 | 20.41% | 21.30% | 53.09% | 55.41% | 12.56% |
| 2 | 3 | 40 | 20.00% | 32.50% | 46.15% | 75.00% | 21.88% |

Groups excluded for insufficient support: 3.

Small groups may have unstable performance estimates. Larger and more representative evaluation samples are needed for stronger conclusions.

## 7. Limitations and Responsible Use

1. **Historical data:** The dataset may not represent current lending populations or market conditions.
2. **Predictive, not causal:** SHAP and interaction values explain model behaviour, not causal relationships.
3. **Raw-margin explanations:** SHAP values explain the XGBoost raw margin, not calibrated probabilities.
4. **Group disparities:** Differences require investigation. No single fairness metric establishes fairness.
5. **Small groups:** Small demographic groups can produce unstable estimates.
6. **Sensitive attributes:** SEX and MARRIAGE require careful governance review. Removing them does not automatically remove proxy information.
7. **External validation:** A more recent and representative dataset is required before real-world deployment.
8. **Human oversight:** This is a portfolio demonstration, not a production credit-decision system or a substitute for regulatory and model-risk review.

## 8. Conclusion

The final tuned and calibrated XGBoost model demonstrates useful predictive performance on the held-out test set.

SHAP analysis identifies repayment status, repayment delays, bill balances and credit utilization as influential features.

Interaction analysis highlights combinations of repayment behaviour and payment/balance features.

The fairness audit identifies group-level differences that warrant further investigation and responsible governance.

These findings are model diagnostics on historical data, not proof of causation or legal fairness.

---

## Source Reports

- `reports/final_model_evaluation.json`
- `reports/shap_analysis_report.json`
- `reports/shap_global_feature_importance.csv`
- `reports/shap_interaction_report.json`
- `reports/fairness_analysis_report.json`

This report uses existing outputs. It does not retrain, recalibrate or modify the model or test dataset.