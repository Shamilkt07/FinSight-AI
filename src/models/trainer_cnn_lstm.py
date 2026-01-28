# src/models/trainer_cnn_lstm.py
"""
CNN-LSTM Trainer for FinSight AI v2 (TensorFlow/Keras)
Day 13: Model architecture, build, logging, exception handling
Day 14: Full training pipeline with callbacks, checkpointing & validation
"""

import logging
import os
import traceback
from pathlib import Path
from typing import Any, Dict

import mlflow
import mlflow.tensorflow
import tensorflow as tf
import yaml
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.layers import (LSTM, Conv1D, Dense, Dropout, Input,
                                     MaxPooling1D)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam

logger = logging.getLogger(__name__)


class CNNLSTMTrainer:
    """
    Trainer class for CNN-LSTM model with MLflow tracking.
    """

    def __init__(self, config_path: str = "configs/cnn_lstm.yaml"):
        self.config = self._load_config(config_path)
        self.model = None

        # Initialize MLflow experiment
        mlflow.set_experiment("FinSight_CNN_LSTM")
        logger.info("CNNLSTMTrainer initialized with MLflow")

    def _load_config(self, path: str) -> Dict[str, Any]:
        """Load and validate YAML config."""
        try:
            with open(path, "r") as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            logger.error(f"Failed to load config {path}", exc_info=True)
            raise

    def build_model(self) -> None:
        """Builds the CNN-LSTM architecture."""
        try:
            model = Sequential(name="CNN_LSTM_Stock_Predictor")

            # Input Layer
            model.add(
                Input(shape=(self.config["seq_len"], self.config["num_features"]))
            )

            # Conv1D Layer (Pattern Detection)
            model.add(
                Conv1D(
                    filters=self.config["filters"],
                    kernel_size=self.config["kernel_size"],
                    activation="relu",
                    padding="same",
                )
            )
            model.add(MaxPooling1D(pool_size=2))

            # LSTM Layer (Time Sequence Memory)
            model.add(LSTM(units=self.config["lstm_units"], return_sequences=False))
            model.add(Dropout(self.config["dropout"]))

            # Dense Layers (Decision Making)
            model.add(Dense(32, activation="relu"))
            model.add(Dropout(self.config["dropout"]))
            model.add(Dense(1, activation="sigmoid"))

            model.compile(
                optimizer=Adam(learning_rate=self.config["learning_rate"]),
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )

            self.model = model
            logger.info("Model built successfully.")
        except Exception as e:
            logger.error("Failed to build model", exc_info=True)
            raise

    def train(self, X_train, y_train, X_val, y_val):
        """
        Train the model and log everything to MLflow.
        """
        if self.model is None:
            self.build_model()

        logger.info(f"Starting MLflow Run...")

        # START MLFLOW RUN
        with mlflow.start_run():
            # 1. Log Hyperparameters
            mlflow.log_params(self.config)

            # 2. Callbacks
            early_stop = EarlyStopping(
                monitor="val_loss",
                patience=self.config.get("patience", 5),
                restore_best_weights=True,
                verbose=1,
            )

            # Auto-log Keras metrics (Loss, Accuracy) every epoch
            mlflow.tensorflow.autolog()

            try:
                history = self.model.fit(
                    X_train,
                    y_train,
                    validation_data=(X_val, y_val),
                    epochs=self.config["epochs"],
                    batch_size=self.config["batch_size"],
                    callbacks=[early_stop],
                    verbose=1,
                )

                # 3. Log Final Metrics Manually (Optional, but good for summary)
                final_acc = history.history["accuracy"][-1]
                final_val_acc = history.history["val_accuracy"][-1]
                mlflow.log_metric("final_train_accuracy", final_acc)
                mlflow.log_metric("final_val_accuracy", final_val_acc)

                logger.info(f"Training finished. Final Val Acc: {final_val_acc:.4f}")
                return history

            except Exception as e:
                logger.error("Training failed", exc_info=True)
                raise RuntimeError(f"Training failed: {str(e)}") from e

    def load_saved_model(self, path: str):
        """Helper to load a model file (for evaluation scripts)"""
        if os.path.exists(path):
            self.model = load_model(path)
            logger.info(f"Model loaded from {path}")
        else:
            logger.error(f"Model file not found: {path}")

    def save_model(self, path: str = "models/cnn_lstm/v1/best_model.h5") -> None:
        """Save Keras model"""
        if self.model is None:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        logger.info(f"Model saved to {path}")
