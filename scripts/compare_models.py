# scripts/compare_models.py

import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import dump, load
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

# 1. SETUP PATHS (Fixes ModuleNotFoundError)
# Add the project root to Python path so we can import 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.trainer_cnn_lstm import CNNLSTMTrainer

# === CONFIG ===
STOCK_TICKER = "RELIANCE.NS"  # OR "RELIANCE.csv" if that's your folder name
DATA_PATH = os.path.join("data", "processed", STOCK_TICKER)
XGB_MODEL_PATH = "models/xgb/v1/xgb_model.json"  # XGBoost prefers .json now
CNN_MODEL_PATH = "models/cnn_lstm/v1/best_model.h5"

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)


# === HELPER: Create Sequences from CSV (If .npy doesn't exist) ===
def create_sequences(data, seq_len=20):
    """Converts DataFrame to 3D array (samples, 20, features)"""
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        x = data.iloc[i : (i + seq_len)].values
        y = data.iloc[i + seq_len]["Target"]  # Assumes 'Target' column exists
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


# === LOAD REAL DATA ===
print("--- 1. Loading Real Test Data ---")

# Try loading .npy first (Fastest)
if os.path.exists(os.path.join(DATA_PATH, "X.npy")):
    print(f"Loading cached .npy files from {DATA_PATH}...")
    X = np.load(os.path.join(DATA_PATH, "X.npy"))
    y = np.load(os.path.join(DATA_PATH, "y.npy"))
else:
    # Fallback: Load from CSV and process on the fly
    csv_file = os.path.join(DATA_PATH, "test.csv")  # Looking for test.csv
    if not os.path.exists(csv_file):
        # Fallback 2: Look for main data file and split it
        csv_file = os.path.join(DATA_PATH, "data.csv")  # Or whatever your main file is

    print(f"Loading data from CSV: {csv_file}...")
    if not os.path.exists(csv_file):
        raise FileNotFoundError(
            f"CRITICAL: Could not find data at {csv_file}. Please check your data folder."
        )

    df = pd.read_csv(csv_file)

    # Ensure 'Target' exists (0 or 1)
    if "Target" not in df.columns:
        # Create a dummy target if missing (Just for testing flow, ideally this comes from processing)
        print("Warning: 'Target' column missing. Creating dummy target for testing.")
        df["Target"] = np.where(df["Close"].shift(-1) > df["Close"], 1, 0)
        df = df.dropna()

    # Drop non-feature columns for X (Keep only OHLCV)
    feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    # If you have indicators, add them to feature_cols

    # Create Sequences
    X, y = create_sequences(df[feature_cols + ["Target"]], seq_len=20)
    # X needs to be just features, remove Target from X
    X = X[:, :, :-1]

# Split into Test Set (Taking last 20% as test)
split_idx = int(len(X) * 0.8)
X_test = X[split_idx:]
y_test = y[split_idx:]
print(f"Test Data Shape: {X_test.shape}")  # Should be (Samples, 20, 5)


# === METRICS FUNCTION ===
def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


# === EVALUATE XGBOOST ===
print("\n--- 2. Evaluating XGBoost ---")
X_test_flat = X_test.reshape(X_test.shape[0], -1)  # Flatten 3D -> 2D for XGBoost

if os.path.exists(XGB_MODEL_PATH):
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(XGB_MODEL_PATH)
    print("Loaded existing XGBoost model.")
else:
    print("XGBoost model not found. Training a baseline model now...")
    # Train on the first 80% of data just to have a comparison
    X_train_flat = X[:split_idx].reshape(split_idx, -1)
    y_train = y[:split_idx]

    xgb_model = xgb.XGBClassifier(n_estimators=50, max_depth=5, eval_metric="logloss")
    xgb_model.fit(X_train_flat, y_train)

    # Save for next time
    os.makedirs(os.path.dirname(XGB_MODEL_PATH), exist_ok=True)
    xgb_model.save_model(XGB_MODEL_PATH)
    print(f"Trained and saved baseline XGBoost to {XGB_MODEL_PATH}")

y_pred_xgb = xgb_model.predict(X_test_flat)
xgb_metrics = compute_metrics(y_test, y_pred_xgb)

# === EVALUATE CNN-LSTM ===
print("\n--- 3. Evaluating CNN-LSTM ---")
if os.path.exists(CNN_MODEL_PATH):
    trainer = CNNLSTMTrainer("configs/cnn_lstm.yaml")
    trainer.load_saved_model(CNN_MODEL_PATH)

    y_pred_prob = trainer.model.predict(X_test, verbose=0)
    y_pred_cnn = (y_pred_prob > 0.5).astype(int).flatten()
    cnn_metrics = compute_metrics(y_test, y_pred_cnn)
else:
    print("❌ Error: CNN-LSTM model file missing. Run Day 14 training first.")
    cnn_metrics = {"accuracy": 0, "f1": 0}  # Dummy metrics to prevent crash

# === SAVE REPORTS ===
with open(os.path.join(REPORT_DIR, "xgb_metrics.json"), "w") as f:
    json.dump(xgb_metrics, f, indent=4)

with open(os.path.join(REPORT_DIR, "cnn_lstm_metrics.json"), "w") as f:
    json.dump(cnn_metrics, f, indent=4)

# === CONCLUSION ===
print("\n" + "=" * 40)
print("🤖 FINAL MODEL COMPARISON REPORT")
print("=" * 40)
print(f"{'Metric':<15} | {'CNN-LSTM':<10} | {'XGBoost':<10}")
print("-" * 40)
for k in ["accuracy", "precision", "recall", "f1"]:
    print(
        f"{k.capitalize():<15} | {cnn_metrics.get(k,0):.4f}     | {xgb_metrics.get(k,0):.4f}"
    )
print("=" * 40)

winner = "Tie"
if cnn_metrics.get("f1", 0) > xgb_metrics.get("f1", 0):
    winner = "CNN-LSTM"
elif xgb_metrics.get("f1", 0) > cnn_metrics.get("f1", 0):
    winner = "XGBoost"

print(f"\n CONCLUSION: **{winner}**")
