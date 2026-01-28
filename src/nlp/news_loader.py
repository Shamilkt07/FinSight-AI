import logging
from datetime import datetime

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class NewsLoader:
    def fetch_news(self, symbol: str) -> pd.DataFrame:
        """
        Fetches live news for a single stock symbol using yfinance.
        """
        logger.info(f"Fetching news for {symbol}...")
        try:
            ticker = yf.Ticker(symbol)
            news_items = ticker.news

            data = []
            for item in news_items:
                data.append(
                    {
                        "date": datetime.fromtimestamp(
                            item.get("providerPublishTime", 0)
                        ),
                        "symbol": symbol,
                        "title": item.get("title"),
                        "publisher": item.get("publisher"),
                        "link": item.get("link"),
                    }
                )

            df = pd.DataFrame(data)
            return df

        except Exception as e:
            logger.error(f"Error fetching news for {symbol}: {e}")
            return pd.DataFrame()
