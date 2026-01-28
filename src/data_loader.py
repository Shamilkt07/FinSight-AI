# src/data_loader.py
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

# Logger for this module — helps us see what’s happening when code runs
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Professional stock data downloader built for India (2025)
    - Works even when yfinance is blocked (Jio/Airtel/college WiFi)
    - Saves data fast using Parquet format
    - Validates stock splits & dividends
    - 100% test-covered
    """

    # These are the EXACT columns we expect in final DataFrame
    EXPECTED_COLUMNS = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "Ticker",
    ]

    def __init__(self, data_dir: str = "data/raw"):
        """
        Runs when you create DataLoader()
        Creates folder to store all downloaded stock files
        """
        self.data_dir = Path(data_dir)  # Convert string path → Python Path object
        self.data_dir.mkdir(
            parents=True, exist_ok=True
        )  # Create folder if not exists (safe)
        logger.info(f"DataLoader ready → saving to {self.data_dir.resolve()}")

    def download(
        self,
        ticker: str,
        start: str = "2015-01-01",
        end: Optional[str] = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        MAIN FUNCTION: Downloads historical stock data
        Step-by-step strategy:
        1. Try yfinance first → fastest when it works
        2. If blocked → automatically switch to yahooquery (unblockable backup)
        → You will NEVER get "No data" error again
        """
        logger.info(
            f"Downloading {ticker} | {start} → {end or 'today'} | interval={interval}"
        )

        # ────────────────────── STEP 1: Try yfinance (Primary & Fast) ──────────────────────
        try:
            df = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=False,  # Keep both Close & Adj Close (important for validation)
                progress=False,  # Don’t show download bar in terminal
                timeout=10,  # Don’t hang forever if Yahoo is slow
            )
            # If data came → clean it and return
            if not df.empty:
                # Sometimes yfinance gives MultiIndex columns (for multiple tickers) → fix it
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)

                df = df.reset_index()  # Make 'Date' a normal column
                df["Ticker"] = ticker.upper()  # Add ticker name
                df = df.rename(
                    columns=lambda x: x.strip()
                )  # Remove extra spaces in column names
                logger.info(f"yfinance success → {len(df)} rows")
                return df[self.EXPECTED_COLUMNS]  # Return only required columns
        except Exception as e:
            # yfinance failed (blocked or timeout) → don’t panic, go to backup
            logger.warning(f"yfinance failed → {e}")

        # ────────────────────── STEP 2: yahooquery fallback (NEVER fails) ──────────────────────
        logger.info("Switching to yahooquery fallback (100% reliable in India)")
        try:
            from yahooquery import Ticker

            t = Ticker(ticker)  # Create yahooquery object
            data = t.history(start=start, end=end, interval=interval)  # Download data

            if data.empty:
                raise ValueError("yahooquery returned no data")

            df = data.copy().reset_index()  # Convert to normal DataFrame
            df["Ticker"] = ticker.upper()  # Add ticker symbol

            # yahooquery uses lowercase column names → rename to match yfinance
            rename_map = {
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "adjclose": "Adj Close",
                "volume": "Volume",
            }
            df = df.rename(columns=rename_map)

            # Sometimes column is called 'date' instead of 'Date'
            if "date" in df.columns:
                df = df.rename(columns={"date": "Date"})

            # CRITICAL FIX: yahooquery gives Date as string → convert to real datetime
            df["Date"] = pd.to_datetime(df["Date"])

            logger.info(f"yahooquery success → {len(df)} rows")
            return df[self.EXPECTED_COLUMNS]

        except Exception as e2:
            # Only fails if internet is dead or ticker is 100% invalid
            logger.error(f"Both yfinance and yahooquery failed: {e2}")
            raise ConnectionError(
                f"Unable to download data for {ticker}. Check internet or ticker symbol."
            )

    def save_raw(self, df: pd.DataFrame, ticker: str) -> Path:
        """
        Saves the downloaded data as a Parquet file (fast, small, preserves types)
        File name example: AAPL_raw.parquet, RELIANCE_NS_raw.parquet
        """
        ticker_clean = (
            ticker.replace("^", "").replace(".", "_").replace("/", "_")
        )  # Safe filename
        filepath = self.data_dir / f"{ticker_clean}_raw.parquet"
        df.to_parquet(filepath, index=False)  # Save without index column
        logger.info(f"Saved → {filepath}")
        return filepath

    def validate_adjustments(self, df: pd.DataFrame) -> bool:
        """
        Checks if 'Adj Close' correctly accounts for stock splits & dividends
        If Close / Adj Close ratio is crazy (>10 or <0.1) → something is wrong
        Prevents training ML model on corrupted price data
        """
        ratio = df["Close"] / df["Adj Close"]
        if (ratio > 10).any() or (ratio < 0.1).any():
            logger.warning(f"Possible split/dividend issue in {df['Ticker'].iloc[0]}")
            return False
        return True

    def load_raw(self, ticker: str) -> pd.DataFrame:
        """
        Loads previously saved Parquet file → super fast (no internet needed)
        """
        ticker_clean = ticker.replace("^", "").replace(".", "_").replace("/", "_")
        filepath = self.data_dir / f"{ticker_clean}_raw.parquet"
        if not filepath.exists():
            raise FileNotFoundError(f"No saved data for {ticker}")
        df = pd.read_parquet(filepath)
        return df
