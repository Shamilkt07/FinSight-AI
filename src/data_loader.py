import os

import pandas as pd
import yfinance as yf

from src.logger import logger


class DataLoader:
    """
    Download, clean, and save OHLCV data (using yfinance).
    """

    def __init__(self, save_dir="data/processed"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def download(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """
        Download OHLCV data for a specific stock ticker.
        """
        logger.info(f"Downloading data for: {ticker}")
        df = yf.download(ticker, start=start, end=end, progress=False)

        if df.empty:
            logger.error(f"No data returned for ticker {ticker}.")
            raise ValueError(f"No data found for {ticker}")

        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic cleaning: drop NaN values and rename Date column.
        """
        logger.info("Cleaning dataset")
        df = df.dropna().reset_index()

        if "Date" in df.columns:
            df.rename(columns={"Date": "date"}, inplace=True)

        return df

    def save(self, df: pd.DataFrame, filename: str) -> str:
        """
        Save DataFrame to Parquet file inside save_dir.
        """
        if not filename.endswith(".parquet"):
            filename = filename + ".parquet"

        path = os.path.join(self.save_dir, filename)
        df.to_parquet(path, index=False)
        logger.info(f"Saved processed dataset → {path}")
        return path
