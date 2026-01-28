# tests/test_backtester.py
"""
Day 10 – Unit Tests for Backtester
Tests on synthetic data to make sure everything works
"""

import numpy as np
import pandas as pd
import pytest

from src.eval.backtester import Backtester


@pytest.fixture
def synthetic_data():
    """Create fake data for testing"""
    dates = pd.date_range("2024-01-01", periods=1000, freq="D", tz="UTC")
    X = np.random.randn(1000, 20, 8)  # random sequences
    y = np.random.randint(0, 2, 1000)  # random labels
    return X, y, dates


def test_backtest_rolling_window(synthetic_data):
    """Test that backtest runs and returns results"""
    X, y, dates = synthetic_data
    bt = Backtester()
    results = bt.backtest_rolling_window(
        X, y, dates, train_days=300, test_days=50, step=50
    )
    assert len(results) > 0
    assert "accuracy" in results.columns
    assert "sharpe" in results.columns


def test_backtest_metrics_reasonable(synthetic_data):
    """Test that metrics are in reasonable range"""
    X, y, dates = synthetic_data
    bt = Backtester()
    results = bt.backtest_rolling_window(
        X, y, dates, train_days=400, test_days=60, step=30
    )
    assert 0.4 < results["accuracy"].mean() < 0.7  # random data should be around 50%
