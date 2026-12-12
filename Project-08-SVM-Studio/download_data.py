from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip"
OUT = Path(__file__).parent / "data" / "banknote_authentication.csv"
COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the official UCI Banknote Authentication dataset...")
    with urlopen(URL, timeout=40) as response:
        archive = ZipFile(BytesIO(response.read()))
    candidates = [n for n in archive.namelist() if n.lower().endswith(".txt") and "banknote" in n.lower()]
    if not candidates:
        raise RuntimeError("Could not locate the banknote data file in the UCI archive.")
    with archive.open(candidates[0]) as f:
        df = pd.read_csv(f, header=None, names=COLUMNS)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows and {len(df.columns)} columns to: {OUT}")
    print(df.head())

if __name__ == "__main__":
    main()
