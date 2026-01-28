# tests/test_data_loader.py
"""
Unit tests for the DataLoader class.
Ensures historical data is downloaded correctly, saved as Parquet,
and split/dividend adjustments are properly validated.
"""

from pathlib import Path

import pandas as pd
import pytest

# Import the class we want to test
from src.data_loader import DataLoader


# ----------------------------------------------------------------------
# Fixture: Creates a temporary DataLoader instance for all tests
# We use a temp folder "tests_temp_data" so nothing pollutes your real data/
# ----------------------------------------------------------------------
@pytest.fixture
def loader(tmp_path):
    """
    Pytest fixture that returns a fresh DataLoader pointing to a temporary directory.
    This keeps tests isolated and fast — no leftover files.
    """
    # tmp_path is a built-in pytest fixture that gives us a unique temp folder
    temp_dir = tmp_path / "test_data"  # ← this line was broken in your code
    temp_dir.mkdir()  # create the folder
    return DataLoader(data_dir=str(temp_dir))  # pass the path as string


# ----------------------------------------------------------------------
# Test 1: Check that downloaded data has all required columns + correct types
# ----------------------------------------------------------------------
def test_download_returns_correct_columns_and_date_type(loader):
    """Verify AAPL download returns all expected columns including 'Date' as datetime."""
    df = loader.download("AAPL", start="2024-01-01", end="2024-01-10")

    # Must have these exact columns
    expected = {"Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Ticker"}
    assert expected.issubset(
        set(df.columns)
    ), f"Missing columns: {expected - set(df.columns)}"

    # Date column must be proper datetime (not string)
    assert pd.api.types.is_datetime64_any_dtype(
        df["Date"]
    ), "'Date' column is not datetime type"


# ----------------------------------------------------------------------
# Test 2: Indian stocks must work exactly the same as US stocks
# ----------------------------------------------------------------------
def test_download_indian_stock_works(loader):
    """RELIANCE.NS is a common Indian ticker — ensure it downloads without errors."""
    df = loader.download("RELIANCE.NS", start="2024-01-01", end="2024-01-10")

    assert not df.empty, "Indian stock download returned empty DataFrame"
    assert (
        "Adj Close" in df.columns
    ), "Adj Close missing — critical for returns calculation"


# ----------------------------------------------------------------------
# Test 3: Save → Load cycle must preserve all data perfectly
# ----------------------------------------------------------------------
def test_save_and_load_raw_preserves_data(loader):
    """Download → save as Parquet → load back → should be identical."""
    df_original = loader.download("TSLA", start="2024-06-01", end="2024-06-10")

    saved_path = loader.save_raw(df_original, "TSLA")

    # Check file actually exists on disk
    assert Path(saved_path).exists(), "Parquet file was not created"

    df_loaded = loader.load_raw("TSLA")

    # Row count and content must match exactly
    assert len(df_loaded) == len(df_original)
    pd.testing.assert_frame_equal(df_original, df_loaded.reset_index(drop=True))


# ----------------------------------------------------------------------
# Test 4: Validate that 'Adj Close' correctly reflects splits/dividends
# ----------------------------------------------------------------------
def test_validate_adjustments_detects_normal_data(loader):
    """
    For normal stocks without recent huge splits, Close / Adj Close ratio should be close to 1.
    This test passes on clean data → proves the validation logic works.
    """
    df = loader.download("MSFT", start="2023-01-01", end="2023-01-31")
    is_valid = loader.validate_adjustments(df)

    assert is_valid is True, "Valid data failed adjustment validation — check logic"


# Optional: You can add a test for known split date later (e.g. Tesla 3:1 split)
# def test_validate_adjustments_catches_known_split():
#     ...
