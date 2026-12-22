"""Retrieve the UCI Default of Credit Card Clients dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "default_of_credit_card_clients.csv"


def download_dataset() -> pd.DataFrame:
    """Download the dataset through ucimlrepo and persist a local CSV."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError("Missing dependency. Run `pip install -r requirements.txt`.") from exc

    dataset = fetch_ucirepo(id=350)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    if targets.shape[1] != 1:
        raise ValueError(f"Expected one target column, found {targets.shape[1]}.")

    target_name = "default.payment.next.month"
    target = targets.iloc[:, 0].rename(target_name)
    frame = pd.concat([features.reset_index(drop=True), target.reset_index(drop=True)], axis=1)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RAW_FILE, index=False)

    metadata = {
        "uci_id": 350,
        "dataset_name": "Default of Credit Card Clients",
        "source_url": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "doi": "https://doi.org/10.24432/C55S3H",
        "creator": "I-Cheng Yeh",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "rows": int(frame.shape[0]),
        "columns_including_target": int(frame.shape[1]),
        "target": target_name,
        "target_values": sorted(frame[target_name].dropna().unique().tolist()),
        "feature_names": list(features.columns),
    }
    import json
    (RAW_DIR / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(frame):,} rows and {frame.shape[1]} columns to {RAW_FILE}")
    print(frame[target_name].value_counts(dropna=False).sort_index().to_string())
    return frame


if __name__ == "__main__":
    download_dataset()
