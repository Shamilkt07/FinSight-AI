##This script ties everything together. It reads your config, fetches data for all stocks, cleans it, and saves one combined file.

import logging
import os
import sys
import time

import pandas as pd
import yaml

# Fix path to find 'src'
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.logger import setup_logging
from src.nlp.news_loader import NewsLoader
from src.nlp.text_cleaner import TextCleaner


def main():
    setup_logging()
    logger = logging.getLogger(__name__)

    # 1. Load Watchlist
    try:
        with open("configs/watchlist.yaml", "r") as f:
            config = yaml.safe_load(f)
            watchlist = config.get("tickers", [])
    except FileNotFoundError:
        logger.error("Config file not found! Using default.")
        watchlist = ["RELIANCE.NS", "AAPL"]

    logger.info(f"--- Starting Sentiment Collection for {len(watchlist)} stocks ---")

    loader = NewsLoader()
    all_news = []

    # 2. Loop through Watchlist
    for symbol in watchlist:
        df = loader.fetch_news(symbol)

        if not df.empty:
            # Clean the titles
            df["cleaned_title"] = df["title"].apply(TextCleaner.clean)
            all_news.append(df)
            logger.info(f"✅ {symbol}: Found {len(df)} articles.")
        else:
            logger.warning(f"⚠️ {symbol}: No news found.")

        # Sleep to be polite to the server
        time.sleep(1)

    # 3. Save Master Database
    if all_news:
        master_df = pd.concat(all_news, ignore_index=True)

        # Ensure directory exists
        os.makedirs("data/processed", exist_ok=True)

        save_path = "data/processed/sentiment_master_db.csv"
        master_df.to_csv(save_path, index=False)

        logger.info("=" * 40)
        logger.info(f"🎉 SUCCESS! Collected {len(master_df)} total headlines.")
        logger.info(f"💾 Database saved to: {save_path}")
        logger.info("=" * 40)
    else:
        logger.error("Failed to collect any news.")


if __name__ == "__main__":
    main()
