# src/features.py
"""
Day 3 – Professional Feature Engineering Module
Follows your exact timetable plan
Used by hedge funds & top Kaggle traders
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Adds powerful technical indicators + saves scaler for live trading
    Works on clean daily data from DataCleaner
    """

    def __init__(self, scaler_type: str = "MinMax"):
        self.scaler_type = scaler_type
        self.scaler = MinMaxScaler() if scaler_type == "MinMax" else StandardScaler()
        self.feature_columns: List[str] = []
        logger.info(f"FeatureEngineer ready → using {scaler_type} scaler")

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MAIN METHOD – Adds all required indicators as per your Day 3 plan
        Input: Clean daily DataFrame
        Output: Same DataFrame + new indicator columns
        """
        df = df.copy()
        close = df["Adj Close"]  # Always use Adj Close for indicators!

        # 1. Moving Averages (7-day & 21-day)
        df["MA_7"] = close.rolling(window=7).mean()
        df["MA_21"] = close.rolling(window=21).mean()

        # 2. RSI (14-day) – Overbought/Oversold
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI_14"] = 100 - (100 / (1 + rs))

        # 3. MACD
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema_12 - ema_26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # 4. 20-day Volatility (standard deviation of returns)
        df["Returns"] = close.pct_change()
        df["Volatility_20"] = df["Returns"].rolling(window=20).std()

        # 5. Daily Returns (target + feature)
        df["Return_1d"] = df["Returns"]  # Today’s return
        df["Return_1d_forward"] = df["Returns"].shift(
            -1
        )  # Tomorrow’s return (what we predict)

        # Drop temporary column
        df = df.drop(columns=["Returns"], errors="ignore")

        # Save feature column names (for scaling & live trading)
        self.feature_columns = [
            "MA_7",
            "MA_21",
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "MACD_Hist",
            "Volatility_20",
            "Return_1d",
        ]

        logger.info(f"Indicators added → {len(self.feature_columns)} features")
        return df

    def fit_scaler(self, df: pd.DataFrame) -> None:
        """Fit scaler on training data only"""
        if not self.feature_columns:
            raise ValueError("Run compute_indicators() first")
        self.scaler.fit(df[self.feature_columns])
        logger.info("Scaler fitted on training data")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply saved scaler"""
        df = df.copy()
        df[self.feature_columns] = self.scaler.transform(df[self.feature_columns])
        return df

    def persist_feature_pipeline(
        self, config: Dict[str, Any], save_path: str = "models/scaler.pkl"
    ) -> None:
        """
        Saves everything needed for live trading:
        - Scaler parameters
        - Feature column list
        - Config
        """
        Path("models").mkdir(exist_ok=True)
        pipeline = {
            "scaler": self.scaler,
            "feature_columns": self.feature_columns,
            "config": config,
        }
        joblib.dump(pipeline, save_path)
        logger.info(f"Feature pipeline saved → {save_path}")
