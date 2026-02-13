import pandas as pd
from pathlib import Path

def preprocess_raw_to_clean(raw_path: str, out_path: str) -> None:
    """Minimal passthrough: if raw exists, read and save cleaned; otherwise, no-op.
    Customize with real cleaning steps as needed.
    """
    raw = Path(raw_path)
    if not raw.exists():
        print(f"Raw file not found: {raw}. Skipping.")
        return
    df = pd.read_csv(raw)
    # Example: ensure required columns and drop nulls
    df = df.dropna()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path}")

if __name__ == "__main__":
    preprocess_raw_to_clean(
        raw_path=str(Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'tata_online_retail.csv'),
        out_path=str(Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'cleaned_sales.csv')
    )