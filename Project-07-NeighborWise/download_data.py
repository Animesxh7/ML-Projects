"""Download the UCI Dry Bean dataset and save it as data.csv beside this script."""
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data.csv"

def main():
    print("Fetching UCI Dry Bean dataset (UCI dataset ID: 602)...")
    bean = fetch_ucirepo(id=602)
    features = bean.data.features.copy()
    targets = bean.data.targets.copy()
    data = pd.concat([features, targets], axis=1)
    data.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(data):,} rows and {data.shape[1]} columns to: {DATA_PATH}")
    print("Target column:", data.columns[-1])
    print(data.iloc[:, -1].value_counts())

if __name__ == "__main__":
    main()
