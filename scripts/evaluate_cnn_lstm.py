import os
import sys

# Fix: Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)
print("Added project root to sys.path:", project_root)  #

# scripts/evaluate_cnn_lstm.py
"""
Day 15: Evaluate CNN-LSTM on real data + compute metrics
Compares to XGBoost baseline
"""

import os

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split  # only for dummy fallback

from src.models.trainer_cnn_lstm import CNNLSTMTrainer

# ==================== CONFIG ====================
STOCK_FOLDER = "RELIANCE.NS"  # Change to your stock (e.g. TCS.NS, HDFCBANK.NS)
DATA_ROOT = "data/processed"
MODEL_SAVE_PATH = "models/cnn_lstm/v1/real_trained_model.h5"

# ==================== LOAD REAL DATA ====================
print(f"Loading data for {STOCK_FOLDER}...")
data_path = os.path.join(DATA_ROOT, STOCK_FOLDER)

X = np.load(os.path.join(data_path, "X.npy"))
y = np.load(os.path.join(data_path, "y.npy"))

print(f"Loaded: X shape = {X.shape}, y shape = {y.shape}")

# Chronological split (80% train, 10% val, 10% test) — NO random shuffle!
total = len(y)
train_end = int(0.8 * total)
val_end = int(0.9 * total)

X_train = X[:train_end]
y_train = y[:train_end]
X_val = X[train_end:val_end]
y_val = y[train_end:val_end]
X_test = X[val_end:]
y_test = y[val_end:]

print(f"Split → Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# ==================== TRAIN OR LOAD MODEL ====================
trainer = CNNLSTMTrainer("configs/cnn_lstm.yaml")

if os.path.exists(MODEL_SAVE_PATH):
    print("Loading pre-trained CNN-LSTM model...")
    trainer.load_saved_model(MODEL_SAVE_PATH)
else:
    print("No saved model found — training new one on real data...")
    trainer.train(X_train, y_train, X_val, y_val)
    trainer.save_model(MODEL_SAVE_PATH)

# ==================== EVALUATE ON TEST SET ====================
print("\nEvaluating on test set...")
y_pred_prob = trainer.model.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nCNN-LSTM Test Metrics:")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Save results
with open("reports/cnn_lstm_metrics.txt", "w") as f:
    f.write(
        f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1: {f1:.4f}"
    )
print("Metrics saved to reports/cnn_lstm_metrics.txt")
