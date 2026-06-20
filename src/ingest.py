"""Stage 1 - ingest: load the raw dataset."""
import pandas as pd

def ingest(raw_path: str) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    print(f"[ingest] read {len(df)} rows from {raw_path}")
    return df
