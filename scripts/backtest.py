# scripts/backtest.py
"""
Day 10 – Run backtest on multiple stocks
Uses data from Day 5 and model from Day 9
"""

import numpy as np

from src.eval.backtester import Backtester

print("DAY 10 – BACKTESTING MULTIPLE STOCKS")

# List of stocks we processed in Day 5
stocks = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
for ticker in stocks:
    print(f"\nBacktesting {ticker}...")
    try:
        X = np.load(f"data/processed/{ticker}/X.npy")
        y = np.load(f"data/processed/{ticker}/y.npy")
        dates = np.load(f"data/processed/{ticker}/dates.npy")

        bt = Backtester()
        results = bt.backtest_rolling_window(X, y, dates)

        print(f"{ticker} Average Results:")
        print(results[["accuracy", "sharpe", "cum_return"]].mean())
    except FileNotFoundError:
        print(f"Data not found for {ticker} — run Day 5 script first")
