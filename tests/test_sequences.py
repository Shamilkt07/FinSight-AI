# tests/test_sequences.py
import numpy as np
import pandas as pd
import pytest

from src.sequence_builder import SequenceBuilder


@pytest.fixture
def synthetic_data():
    dates = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
    df = pd.DataFrame(
        {
            "Date": dates,
            "Adj Close": prices,
            "MA_7": prices,
            "MA_21": prices,
            "RSI_14": 50,
            "MACD": 0.1,
            "MACD_Signal": 0.05,
            "MACD_Hist": 0.05,
            "Volatility_20": 0.02,
            "Return_1d": np.random.randn(100) * 0.01,
            "Ticker": "TEST",
        }
    )
    return df


def test_sequence_shape(synthetic_data):
    sb = SequenceBuilder()
    X, y, dates = sb.build_sequences(synthetic_data, seq_len=20)

    assert X.shape == (80, 20, 8)  # 100 - 20 -1 +1 = 80 samples
    assert y.shape == (80,)
    assert len(dates) == 80


def test_label_correctness(synthetic_data):
    sb = SequenceBuilder()
    X, y, _ = sb.build_sequences(synthetic_data, seq_len=20)

    df = synthetic_data.dropna().reset_index(drop=True)
    prices = df["Adj Close"].values

    for i in range(len(y)):
        today = prices[19 + i]
        tomorrow = prices[20 + i]
        expected = 1 if tomorrow > today else 0
        assert y[i] == expected
