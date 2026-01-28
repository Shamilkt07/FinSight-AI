# src/eval/backtester.py
"""
Day 10 – Professional Rolling Window Backtester
Simulates real trading: train on past data → predict next period → slide forward
Calculates classification metrics + real trading performance
Works on any stock we processed in Day 5
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.trainer_ml import MLTrainer

logger = logging.getLogger(__name__)


class Backtester:
    """
    Backtests XGBoost model using realistic rolling window
    No future data leakage — exactly how real traders test
    """

    def __init__(self, model_path: str = "models/xgb/v1/xgb_model.joblib"):
        """
        Loads the trained model from Day 9
        """
        self.trainer = MLTrainer()
        self.trainer.load_model(model_path)
        logger.info(f"Backtester ready → loaded model from {model_path}")

    def backtest_rolling_window(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.DatetimeIndex,
        train_days: int = 500,
        test_days: int = 60,
        step: int = 30,
    ) -> pd.DataFrame:
        """
        MAIN FUNCTION – Rolling window backtest
        Example:
            train_days = 500 → train on first 500 days
            test_days = 60 → test on next 60 days
            step = 30 → slide forward 30 days and repeat

        Returns DataFrame with results for each window
        """
        logger.info(
            f"Starting rolling backtest | train={train_days} | test={test_days} | step={step}"
        )
        results = []
        total_samples = len(y)

        # Loop through time, creating sliding windows
        for start in range(0, total_samples - train_days - test_days + 1, step):
            train_end = start + train_days
            test_end = train_end + test_days

            # Split data for this window
            X_train, y_train = X[start:train_end], y[start:train_end]
            X_test, y_test = X[train_end:test_end], y[train_end:test_end]
            test_dates = dates[train_end:test_end]

            # Train model on training window
            self.trainer.train(X_train, y_train)

            # Predict on test window
            probs = self.trainer.predict_proba(X_test)
            preds = (probs > 0.5).astype(int)  # 1 = buy, 0 = no buy

            # Classification metrics (how good at predicting up/down)
            acc = (preds == y_test).mean()
            tp = ((preds == 1) & (y_test == 1)).sum()
            fp = ((preds == 1) & (y_test == 0)).sum()
            fn = ((preds == 0) & (y_test == 1)).sum()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            # Trading metrics – FIXED VERSION (no np.cummax)
            # Get daily returns from last day of each sequence
            adj_close = X_test[:, -1, 0]  # last day's Adj Close for each sample
            daily_returns = np.diff(adj_close) / adj_close[:-1]  # % change
            strategy_returns = daily_returns * preds[:-1]  # buy only when predicted 1

            cum_returns = np.cumprod(1 + strategy_returns) - 1  # total profit
            sharpe = (
                strategy_returns.mean() / strategy_returns.std() * np.sqrt(252)
                if strategy_returns.std() > 0
                else 0
            )
            # Fixed max drawdown using np.maximum.accumulate
            cum_max = np.maximum.accumulate(cum_returns)
            max_dd = (cum_returns - cum_max).min()

            # Save results for this window
            results.append(
                {
                    "start_date": pd.to_datetime(test_dates[0]).date(),
                    "end_date": pd.to_datetime(test_dates[-1]).date(),
                    "accuracy": round(acc, 4),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "sharpe": round(sharpe, 4),
                    "max_drawdown": round(max_dd, 4),
                    "cum_return": round(cum_returns[-1], 4),
                }
            )

        # Convert to DataFrame and save reports
        df_results = pd.DataFrame(results)
        df_results.to_csv("backtest_report.csv", index=False)
        df_results.to_html("backtest_report.html", index=False)
        logger.info("Backtest complete → reports saved")
        print("Backtest report saved as backtest_report.csv and .html")
        return df_results
