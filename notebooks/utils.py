# notebooks/utils.py
from pathlib import Path

import numpy as np
import pandas as pd


def load_stock(ticker: str = "AAPL"):
    """Loads the immortal data we saved in Day 5"""
    base = Path("../data/processed") / ticker.upper()
    X = np.load(base / "X.npy")
    y = np.load(base / "y.npy")
    dates = np.load(base / "dates.npy")
    features = pd.read_json(base / "features.json")["features"].tolist()

    df = pd.DataFrame(X.reshape(X.shape[0], -1))  # flatten sequences
    df.columns = [f"{feat}_t{i}" for i in range(20) for feat in features]
    df["target"] = y
    df["date"] = pd.to_datetime(dates)
    df = df.set_index("date")
    return df


# Quick test
if __name__ == "__main__":
    df = load_stock("AAPL")
    print(df.head())
    print(f"Shape: {df.shape} | Up ratio: {df['target'].mean():.1%}")
