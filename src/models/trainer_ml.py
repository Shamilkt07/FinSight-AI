# src/models/trainer_ml.py
"""
Day 8 – ML Trainer Skeleton
Professional class to train, save, load XGBoost model
Uses YAML config for easy tuning
"""

import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import xgboost as xgb
import yaml

logger = logging.getLogger(__name__)


class MLTrainer:
    """
    Trains and manages XGBoost binary classifier
    Input: X (sequences), y (0/1 labels)
    Output: Trained model that predicts up/down
    """

    def __init__(self, config_path: str = "configs/xgb.yaml"):
        """
        Load config from YAML file
        """
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

        logger.info(f"MLTrainer ready → using config: {self.config_path}")
        logger.info(f"Model params: {self.config['model_params']}")

        self.model = None
        self.feature_names = None

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list = None) -> None:
        """
        Train XGBoost model on sequences
        X: shape (samples, 20, features) → will be flattened
        y: binary labels (0 or 1)
        """
        logger.info(f"Training started → {X.shape} samples")

        # Flatten sequences: (samples, 20, features) → (samples, 20*features)
        X_flat = X.reshape(X.shape[0], -1)
        if feature_names:
            self.feature_names = [
                f"{name}_t{t}" for t in range(20) for name in feature_names
            ]

        # Create DMatrix (XGBoost's fast format)
        dtrain = xgb.DMatrix(X_flat, label=y, feature_names=self.feature_names)

        # Train model
        params = self.config["model_params"]
        num_boost_round = self.config.get("num_boost_round", 100)

        self.model = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dtrain, "train")],
            verbose_eval=50,
        )

        logger.info("Training complete!")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of price going UP (class 1)"""
        if self.model is None:
            raise ValueError("Model not trained yet!")

        X_flat = X.reshape(X.shape[0], -1)
        dtest = xgb.DMatrix(X_flat)
        probs = self.model.predict(dtest)
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return 1 if probability > threshold, else 0"""
        probs = self.predict_proba(X)
        return (probs > threshold).astype(int)

    def save_model(self, path: str = "models/xgb_model.joblib") -> None:
        """Save trained model + feature names"""
        if self.model is None:
            raise ValueError("No model to save!")

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "config": self.config,
        }
        joblib.dump(save_data, path)
        logger.info(f"Model saved → {path}")

    def load_model(self, path: str = "models/xgb_model.joblib") -> None:
        """Load saved model"""
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found: {path}")

        loaded = joblib.load(path)
        self.model = loaded["model"]
        self.feature_names = loaded.get("feature_names")
        self.config = loaded.get("config", {})
        logger.info(f"Model loaded from {path}")
