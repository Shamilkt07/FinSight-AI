# FinSight AI – Data Pipeline Documentation
**Date: December 8, 2025**  
**Author: Your Name**  
**Commit Hash: 278e8af**  
**Python Version: 3.10.11**  

## 1. Overview
This pipeline downloads, cleans, adds features, builds sequences, and saves ready-to-train data for stock prediction. It works for US and Indian stocks. The goal is to predict if price goes up tomorrow (binary: 1=up, 0=down).
“This pipeline is designed to be extensible for future signals such as news sentiment and chart-pattern features.”

## 2. Data Sources
- **Primary**: Yahoo Finance via yfinance library (free, daily prices)
- **Fallback**: yahooquery (when yfinance is blocked in India)
- **Coverage**: US (AAPL, TSLA, etc.) + Indian (RELIANCE.NS, TCS.NS, etc.)
- **Frequency**: Daily (1d interval)
- **Historical Start**: 2018-01-01 (can change in code)
- **End**: Current date (automatic)

## 3. Sample Parquet Schema (From data/clean/AAPL_clean.parquet)
This is the clean data structure after Day 2. It's a table with these columns:

| Column | Type | Description |
|--------|------|-------------|
| Date | datetime | Daily date (UTC, includes weekends) |
| Open | float | Opening price (ffilled on weekends) |
| High | float | High price |
| Low | float | Low price |
| Close | float | Closing price |
| Adj Close | float | Adjusted for splits/dividends (most important) |
| Volume | float | Trading volume (0 on weekends) |
| Ticker | string | Stock symbol (e.g., "AAPL") |

Example first 3 rows:
Date | Open | High | Low | Close | Adj Close | Volume | Ticker
2018-01-02 | 170.16 | 172.30 | 169.26 | 172.26 | 162.98 | 25555900 | AAPL
2018-01-03 | 172.53 | 174.55 | 171.96 | 172.23 | 162.95 | 29517900 | AAPL
2018-01-04 | 172.08 | 173.47 | 172.08 | 173.03 | 163.71 | 22434600 | AAPL

## 4. Pipeline Steps (How Data Flows)
1. **Download** (Day 1): Get raw prices from Yahoo/yahooquery.
2. **Clean** (Day 2): Add missing days, ffill prices, UTC timezone, drop NaN.
3. **Features** (Day 3): Add MA7/21, RSI, MACD, volatility, returns.
4. **Sequences** (Day 4): Make 20-day clips + binary labels (1=up).
5. **Save** (Day 5): Store X/y/dates as .npy + manifest.json.

## 5. How to Use
To get ready data:  
```python
from src.data_processor import DataProcessor
processor = DataProcessor()
X = np.load('data/processed/AAPL/X.npy')
y = np.load('data/processed/AAPL/y.npy')