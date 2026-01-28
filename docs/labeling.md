# Labeling Strategy – FinSight AI (Dec 2025)

## Label Definition (Binary Classification)
- **1** → Tomorrow's Adjusted Close > Today's Adjusted Close → Price goes UP
- **0** → Tomorrow's Adjusted Close ≤ Today's Adjusted Close → Price goes DOWN or FLAT

## Why This Label?
- Simple and clear
- Balanced (50-55% ones in most stocks)
- Matches real trading: "Buy if model says 1"
- Used by 90% of retail algo traders

## Parameters Used
- `seq_len = 20`     → 20 trading days lookback (~1 month)
- `label_horizon = 1` → Predict next day
- `label_type = 'binary'`

## Future Options (we can add later)
- Multi-class: -1 (big down), 0 (flat), +1 (big up)
- Regression: predict exact % return
- Horizon = 5 days

→ Current choice is best for Day 4–7