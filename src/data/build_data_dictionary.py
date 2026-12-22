"""Build a documented data dictionary for the UCI credit default dataset."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "data_dictionary.csv"

COLUMN_INFO = {
    "X1": ("LIMIT_BAL", "Amount of given credit (NT dollars)", "Numerical", "Feature", "Positive credit limit"),
    "X2": ("SEX", "Recorded customer sex", "Categorical", "Feature", "1=Male; 2=Female"),
    "X3": ("EDUCATION", "Education level", "Categorical", "Feature", "1=Graduate school; 2=University; 3=High school; 4=Others; 0,5,6=Undocumented codes"),
    "X4": ("MARRIAGE", "Marital status", "Categorical", "Feature", "1=Married; 2=Single; 3=Others; 0=Undocumented code"),
    "X5": ("AGE", "Customer age in years", "Numerical", "Feature", "Age in years"),
    "X6": ("PAY_0", "Repayment status in September 2005", "Categorical/Ordinal", "Feature", "-2=No consumption; -1=Paid duly; 0=Revolving credit; 1-8=Payment delay in months"),
    "X7": ("PAY_2", "Repayment status in August 2005", "Categorical/Ordinal", "Feature", "Same repayment-status coding"),
    "X8": ("PAY_3", "Repayment status in July 2005", "Categorical/Ordinal", "Feature", "Same repayment-status coding"),
    "X9": ("PAY_4", "Repayment status in June 2005", "Categorical/Ordinal", "Feature", "Same repayment-status coding"),
    "X10": ("PAY_5", "Repayment status in May 2005", "Categorical/Ordinal", "Feature", "Same repayment-status coding"),
    "X11": ("PAY_6", "Repayment status in April 2005", "Categorical/Ordinal", "Feature", "Same repayment-status coding"),
    "X12": ("BILL_AMT1", "Bill statement amount in September 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X13": ("BILL_AMT2", "Bill statement amount in August 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X14": ("BILL_AMT3", "Bill statement amount in July 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X15": ("BILL_AMT4", "Bill statement amount in June 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X16": ("BILL_AMT5", "Bill statement amount in May 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X17": ("BILL_AMT6", "Bill statement amount in April 2005", "Numerical", "Feature", "NT dollars; negative values preserved"),
    "X18": ("PAY_AMT1", "Previous payment amount in September 2005", "Numerical", "Feature", "NT dollars"),
    "X19": ("PAY_AMT2", "Previous payment amount in August 2005", "Numerical", "Feature", "NT dollars"),
    "X20": ("PAY_AMT3", "Previous payment amount in July 2005", "Numerical", "Feature", "NT dollars"),
    "X21": ("PAY_AMT4", "Previous payment amount in June 2005", "Numerical", "Feature", "NT dollars"),
    "X22": ("PAY_AMT5", "Previous payment amount in May 2005", "Numerical", "Feature", "NT dollars"),
    "X23": ("PAY_AMT6", "Previous payment amount in April 2005", "Numerical", "Feature", "NT dollars"),
}

TARGET = "default.payment.next.month"


def build_data_dictionary() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    df = pd.read_csv(RAW_FILE)
    rows = []

    for original_name in df.columns:
        if original_name == TARGET:
            rows.append({
                "original_name": TARGET,
                "feature_name": "DEFAULT_PAYMENT_NEXT_MONTH",
                "description": "Whether the customer defaulted on payment in the next month",
                "data_type": "Binary",
                "role": "Target",
                "documented_values": "0=No default; 1=Default",
                "treatment_note": "Prediction target; never use as an input feature",
            })
            continue

        if original_name not in COLUMN_INFO:
            raise ValueError(f"Undocumented column: {original_name}")

        name, description, dtype, role, values = COLUMN_INFO[original_name]
        rows.append({
            "original_name": original_name,
            "feature_name": name,
            "description": description,
            "data_type": dtype,
            "role": role,
            "documented_values": values,
            "treatment_note": "Preserve original values pending documented preprocessing decisions",
        })

    dictionary = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    dictionary.to_csv(OUTPUT_FILE, index=False)

    print(f"Created data dictionary: {OUTPUT_FILE}")
    print(f"Documented columns: {len(dictionary)}")
    print(dictionary[["original_name", "feature_name", "role"]].to_string(index=False))

    return dictionary


if __name__ == "__main__":
    build_data_dictionary()
