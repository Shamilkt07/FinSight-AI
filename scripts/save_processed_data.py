# scripts/save_processed_data.py
"""
DAY 5 – SAVE MULTIPLE STOCKS AT ONCE
Run this once → all stocks saved forever
Add new tickers to the list anytime
Old stocks stay safe — never overwritten
"""

from src.data_cleaner import DataCleaner
from src.data_loader import DataLoader
from src.data_processor import DataProcessor
from src.features import FeatureEngineer
from src.sequence_builder import SequenceBuilder

# ================================
# ADD ALL YOUR STOCKS HERE (US + INDIAN)
# ================================
stocks = [
    "AAPL",
    "TSLA",
    "MSFT",
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    # Add more like "GOOGL", "AMZN", "SBIN.NS", etc.
]

start_date = "2018-01-01"

print("DAY 5 – SAVING MULTIPLE STOCKS FOREVER")
print(f"Stocks to process: {stocks}")

loader = DataLoader()
cleaner = DataCleaner()
fe = FeatureEngineer()
sb = SequenceBuilder()
processor = DataProcessor()

for ticker in stocks:
    print(f"\nProcessing {ticker} from {start_date}...")
    try:
        # Step 1: Download
        df_raw = loader.download(ticker, start=start_date)

        # Step 2: Clean
        df_clean = cleaner.clean_data(df_raw)

        # Step 3: Add features
        df_feat = fe.compute_indicators(df_clean)

        # Step 4: Build sequences
        X, y, dates = sb.build_sequences(df_feat, seq_len=20)

        # Step 5: Save this stock
        processor.save_processed_data(
            ticker=ticker, X=X, y=y, dates=dates, feature_names=fe.feature_columns
        )
        print(f"{ticker} SAVED SUCCESSFULLY!")

    except Exception as e:
        print(f"ERROR with {ticker}: {e}")

# Step 6: Update manifest with all stocks
processor.create_manifest()

print("\nALL STOCKS ARE NOW IMMORTAL!")
print("Check data/processed/ folder — each stock has its own folder")
print("Run backtest.py to see results for all stocks")
