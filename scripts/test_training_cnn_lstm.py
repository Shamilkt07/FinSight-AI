# scripts/test_training_day14.py
import os
import sys

import numpy as np

# --- CRITICAL SETUP: Add project root to Python path ---
# This allows us to import from 'src' even though we are inside 'scripts'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.trainer_cnn_lstm import CNNLSTMTrainer


def generate_dummy_data(samples=1000, seq_len=20, features=8):
    """
    Generates random noise that mimics the shape of stock data.

    Args:
        samples (int): How many rows of data to create.
        seq_len (int): The lookback window (must match config).
        features (int): The number of indicators (must match config).

    Returns:
        tuple: (X_data, y_labels)
    """
    # X shape: (1000 samples, 20 days, 5 features)
    X = np.random.random((samples, seq_len, features))

    # y shape: (1000 samples) - Random 0s (Down) and 1s (Up)
    y = np.random.randint(0, 2, samples)

    return X, y


if __name__ == "__main__":
    print("--- 🟢 Starting Day 14 Training Simulation ---")

    # 1. Generate Fake Data
    # We create 800 samples for training and 200 for validation
    print("Step 1: Generating dummy data...")
    X_train, y_train = generate_dummy_data(800, seq_len=20, features=8)
    X_val, y_val = generate_dummy_data(200, seq_len=20, features=8)

    print(f"   - Training Data Shape: {X_train.shape}")
    print(f"   - Validation Data Shape: {X_val.shape}")

    # 2. Initialize Trainer
    print("\nStep 2: Initializing CNN-LSTM Trainer...")
    try:
        # This loads configs/cnn_lstm.yaml automatically
        trainer = CNNLSTMTrainer("configs/cnn_lstm.yaml")
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Could not load config. {e}")
        sys.exit(1)

    # 3. Run Training Loop
    print("\nStep 3: Starting Training Loop (This checks build + fit)...")
    try:
        history = trainer.train(X_train, y_train, X_val, y_val)

        # 4. Success Output
        final_acc = history.history["accuracy"][-1]
        print("\n✅ SUCCESS: Training loop finished without errors!")
        print(f"   - Final Training Accuracy: {final_acc:.4f}")
        print("   - Model saved to: models/cnn_lstm/v1/best_model.h5")

    except Exception as e:
        print(f"\n❌ FAILED: Training crashed. Error details below:")
        print(e)
