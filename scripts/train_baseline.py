# scripts/train_baseline.py
"""
Day 9 – Train baseline XGBoost model
Uses the immortal data from Day 5
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.models.trainer_ml import MLTrainer

print("DAY 9 – TRAINING BASELINE MODEL")

# Load immortal data
X = np.load("data/processed/AAPL/X.npy")
y = np.load("data/processed/AAPL/y.npy")
dates = pd.to_datetime(np.load("data/processed/AAPL/dates.npy"))

print(f"Loaded {X.shape[0]} samples | {X.shape[1]} days | {X.shape[2]} features")

# TimeSeriesSplit – no future data leakage
tscv = TimeSeriesSplit(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    print(f"\nFold {fold+1}/5")
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    trainer = MLTrainer()
    trainer.train(X_train, y_train)

    # Quick validation score
    val_pred = trainer.predict_proba(X_val)
    val_acc = ((val_pred > 0.5) == y_val).mean()
    print(f"Validation Accuracy: {val_acc:.1%}")

# Save final model after all folds
trainer.save_model("models/xgb/v1/xgb_model.joblib")
print("\nFINAL MODEL SAVED → models/xgb/v1/xgb_model.joblib")
