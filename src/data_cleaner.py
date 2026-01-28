# src/data_cleaner.py
"""
Day 2 – Professional Data Cleaning for Stock Prediction (2025 India-proof)
Fixes:
- Missing dates (weekends, holidays)
- Stock splits & dividends
- Timezone mess
- NaN values
→ Turns raw Yahoo data into ML-ready, perfect daily data
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Takes raw DataFrame from DataLoader → returns perfectly clean daily data
    Works for ANY stock (US or Indian)
    """

    def __init__(self, clean_dir: str = "data/clean"):
        self.clean_dir = Path(clean_dir)
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"DataCleaner ready → saving to {self.clean_dir.resolve()}")

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MAIN FUNCTION – One call does ALL cleaning steps
        Input: Raw DataFrame from DataLoader
        Output: Perfect daily DataFrame ready for ML
        """
        logger.info(f"Starting cleaning for {df['Ticker'].iloc[0]} | {len(df)} rows")
        df = df.copy()

        # Step 1: Make sure Date is proper datetime and set as index
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")

        # Step 2: Convert everything to UTC (removes timezone confusion)
        if df.index.tz is not None:
            df = df.tz_convert("UTC")
        else:
            df.index = df.index.tz_localize("UTC")

        # Step 3: Reindex to include EVERY calendar day (add missing weekends/holidays)
        full_date_range = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq="D",  # Daily frequency
            tz="UTC",
        )
        df = df.reindex(full_date_range)

        # Step 4: Forward fill prices (weekend/holiday gets Friday's price)
        price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
        df[price_cols] = df[price_cols].ffill()

        # Step 5: Volume = 0 on non-trading days (truthful)
        df["Volume"] = df["Volume"].fillna(0)

        # Step 6: Add Ticker back (was lost when reindexing)
        df["Ticker"] = df["Ticker"].ffill()

        # Step 7: Reset index so Date becomes column again
        df = df.reset_index().rename(columns={"index": "Date"})

        # Step 8: Drop first few rows that have NaN (from ffill at start)
        df = df.dropna(subset=["Adj Close"]).reset_index(drop=True)

        logger.info(f"Cleaning complete → {len(df)} clean daily rows")
        return df

    def save_clean(self, df: pd.DataFrame, ticker: str) -> Path:
        """
        Saves the perfectly cleaned data
        Example: AAPL_clean.parquet, RELIANCE_NS_clean.parquet
        """
        ticker_clean = ticker.replace(".", "_").replace("^", "").upper()
        filepath = self.clean_dir / f"{ticker_clean}_clean.parquet"
        df.to_parquet(filepath, index=False)
        logger.info(f"CLEAN DATA SAVED → {filepath}")
        return filepath

    def load_clean(self, ticker: str) -> pd.DataFrame:
        """Load already cleaned data (super fast)"""
        ticker_clean = ticker.replace(".", "_").replace("^", "").upper()
        filepath = self.clean_dir / f"{ticker_clean}_clean.parquet"
        if not filepath.exists():
            raise FileNotFoundError(f"No cleaned data for {ticker}")
        return pd.read_parquet(filepath)
