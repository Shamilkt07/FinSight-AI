# tests/test_features.py
"""
Day 3 – Unit Tests for FeatureEngineer
Tests:
1. Correct number of features added
2. Correct column names
3. Indicator values are deterministic (same input → same output)
4. NaN handling in first rows (expected)
5. Scaler fitting & saving works
6. Forward return is correctly shifted
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.features import FeatureEngineer


# Fixture: Create a small, known dataset (10 days of fake but realistic prices)
@pytest.fixture
def sample_clean_data():
    dates = pd.date_range("2024-01-01", periods=50, freq="D", tz="UTC")
    np.random.seed(42)  # Make it 100% repeatable
    close_prices = 100 + np.cumsum(np.random.randn(50) * 0.5)  # Random walk around 100

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": close_prices + np.random.randn(50),
            "High": close_prices + abs(np.random.randn(50)) + 1,
            "Low": close_prices - abs(np.random.randn(50)) - 1,
            "Close": close_prices,
            "Adj Close": close_prices,  # In clean data, Close == Adj Close
            "Volume": np.random.randint(1000000, 10000000, 50),
            "Ticker": "TEST",
        }
    )
    return df


def test_compute_indicators_shape_and_columns(sample_clean_data):
    fe = FeatureEngineer()
    df_out = fe.compute_indicators(sample_clean_data)

    # Expected 8 new feature columns
    expected_features = [
        "MA_7",
        "MA_21",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "MACD_Hist",
        "Volatility_20",
        "Return_1d",
        "Return_1d_forward",
    ]
    assert len(fe.feature_columns) == 8
    for col in expected_features:
        assert col in df_out.columns


def test_deterministic_output(sample_clean_data):
    fe1 = FeatureEngineer()
    fe2 = FeatureEngineer()

    out1 = fe1.compute_indicators(sample_clean_data)
    out2 = fe2.compute_indicators(sample_clean_data)

    pd.testing.assert_frame_equal(out1, out2)  # Must be 100% identical


def test_nan_in_first_rows(sample_clean_data):
    fe = FeatureEngineer()
    df = fe.compute_indicators(sample_clean_data)

    # First 25 rows should have some NaNs (because MA21, Volatility20, etc. need history)
    assert df.iloc[:25][["MA_21", "Volatility_20"]].isna().any().any()
    # Last row should have NaN in forward return (we don't know tomorrow)
    assert pd.isna(df["Return_1d_forward"].iloc[-1])


def test_forward_return_is_tomorrow_return(sample_clean_data):
    fe = FeatureEngineer()
    df = fe.compute_indicators(sample_clean_data)

    # Return_1d_forward at row i should equal Return_1d at row i+1
    assert np.allclose(
        df["Return_1d_forward"].iloc[:-1].values,
        df["Return_1d"].iloc[1:].values,
        equal_nan=True,
    )


def test_scaler_persistence(tmp_path):
    # Create small real data
    dates = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    df = pd.DataFrame(
        {"Date": dates, "Adj Close": np.arange(100, 200), "Ticker": "AAPL"}, index=dates
    ).reset_index(drop=True)

    fe = FeatureEngineer(scaler_type="Standard")
    df_feat = fe.compute_indicators(df)
    fe.fit_scaler(df_feat)

    # Save pipeline
    save_file = tmp_path / "scaler_test.pkl"
    fe.persist_feature_pipeline(
        config={"stock": "AAPL", "version": "v1"}, save_path=str(save_file)
    )

    # Load and check
    loaded = joblib.load(save_file)
    assert isinstance(loaded["scaler"], StandardScaler)
    assert loaded["feature_columns"] == fe.feature_columns
    assert loaded["config"]["stock"] == "AAPL"
