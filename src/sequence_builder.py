# src/sequence_builder.py
"""
Day 4 – Sequence Builder for Time Series Prediction
Converts daily features → 3D sequences for XGBoost/LightGBM/LSTM
Input : Clean + featured DataFrame (from Day 2 + Day 3)
Output: X (numpy array), y (labels), dates index
"""

import logging
from typing import Literal, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SequenceBuilder:
    """
    Creates fixed-length sequences for time-series models
    Default: 20-day lookback → predict if price goes up tomorrow
    """

    def __init__(self):
        logger.info("SequenceBuilder ready")

    def build_sequences(
        self,
        df: pd.DataFrame,
        seq_len: int = 20,
        label_horizon: int = 1,
        label_type: Literal["binary", "regression"] = "binary",
    ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        """
        MAIN FUNCTION – Turns flat table into sequences

        Example:
            seq_len=20 → uses last 20 days of features
            label_horizon=1 → predicts tomorrow
            label_type='binary' → 1 = price up, 0 = price down

        Returns:
            X      → shape (samples, 20, n_features)
            y      → shape (samples,)  → 0 or 1
            dates  → date of the PREDICTION day (not last day of sequence)
        """
        logger.info(
            f"Building sequences | seq_len={seq_len} | horizon={label_horizon} | label={label_type}"
        )

        df = df.copy()
        df = df.sort_values("Date").reset_index(drop=True)

        # Must have these columns from Day 3
        required_cols = ["Adj Close"] + [
            "MA_7",
            "MA_21",
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "MACD_Hist",
            "Volatility_20",
            "Return_1d",
        ]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # Drop rows with NaN (first 30-40 rows usually)
        df = df.dropna().reset_index(drop=True)

        feature_cols = [col for col in required_cols if col != "Adj Close"]
        features = df[feature_cols].values  # 2D array
        prices = df["Adj Close"].values
        dates = df["Date"].values

        X, y, seq_dates = [], [], []

        for i in range(len(df) - seq_len - label_horizon + 1):
            # Sequence: past 20 days
            X.append(features[i : i + seq_len])

            # Label: compare tomorrow vs today
            today_price = prices[i + seq_len - 1]
            future_price = prices[i + seq_len - 1 + label_horizon]

            if label_type == "binary":
                label = 1 if future_price > today_price else 0
            else:  # regression
                label = (future_price - today_price) / today_price

            y.append(label)
            seq_dates.append(
                dates[i + seq_len - 1 + label_horizon]
            )  # date of prediction

        X = np.array(X)
        y = np.array(y)
        seq_dates = pd.to_datetime(seq_dates)

        logger.info(
            f"Sequences built → X.shape={X.shape} | y.shape={y.shape} | {np.mean(y):.1%} up days"
        )
        return X, y, seq_dates
