# src/data_processor.py
"""
DAY 5  FINAL DATA SAVING + MANIFEST
This file does ONE job: Save everything so we never run Day 1–4 again
After today → model training becomes 3 seconds instead of 5 minutes
"""

import json  # This helps us save data in nice readable JSON format
import logging  # This is for printing helpful messages during running
import platform  # This gets your Python version
from datetime import datetime  # This gets the current date and time
from pathlib import Path  # This makes folder paths easy and safe

import numpy as np  # This handles the big number arrays (X, y)
import pandas as pd  # This handles dates and tables

# This helps us read git commit (so we know exactly which code made the data)
try:
    import git  # pip install GitPython → this library talks to Git
except ImportError:
    git = None  # If not installed → we just say "unknown" in manifest

logger = logging.getLogger(__name__)  # This is our message printer


class DataProcessor:
    """
    Takes sequences from Day 4 → saves them permanently + creates manifest
    Like packing your suitcase before a long trip — once done, just grab and go!
    """

    def __init__(self, processed_dir: str = "data/processed"):
        """
        Runs when you create DataProcessor()
        Makes the main folder where all final data lives
        """
        self.processed_dir = Path(processed_dir)  # Convert string to Path object
        self.processed_dir.mkdir(
            parents=True, exist_ok=True
        )  # Create folder if not there
        logger.info(
            f"DataProcessor ready → all final data will be saved in: {self.processed_dir}"
        )

    def save_processed_data(
        self,
        ticker: str,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.DatetimeIndex,
        feature_names: list,
    ) -> None:
        """
        Saves ONE stock's final data
        Creates its own folder: data/processed/AAPL/
        Saves 4 files:
            X.npy      → the 20-day clips (eyes)
            y.npy      → answers (1=up, 0=down)
            dates.npy  → which day we are predicting
            features.json → what each number means
        """
        # Make folder for this stock (e.g., data/processed/AAPL)
        ticker_dir = self.processed_dir / ticker.upper()  # Uppercase for consistency
        ticker_dir.mkdir(parents=True, exist_ok=True)  # Create if not there

        # Save the actual training data — super fast format
        np.save(ticker_dir / "X.npy", X)  # 3D array: (samples, 20, features)
        np.save(ticker_dir / "y.npy", y)  # 1D array: 0 or 1
        np.save(
            ticker_dir / "dates.npy", np.array(dates, dtype="datetime64[ns]")
        )  # Date array

        # Save human-readable feature list
        with open(ticker_dir / "features.json", "w") as f:  # Open file for writing
            json.dump({"features": feature_names}, f, indent=2)  # Save as nice JSON

        logger.info(
            f"SAVED {ticker} → {X.shape} samples | {len(feature_names)} features"
        )
        print(
            f"Saved: data/processed/{ticker}/  (X.npy, y.npy, dates.npy, features.json)"
        )

    def create_manifest(self) -> None:
        """
        Creates ONE file: data/processed/manifest.json
        This is like a birth certificate of your entire dataset
        Tells everyone:
            • When was it made?
            • Which code version?
            • How many stocks?
            • How many samples?
            • What labeling rule?
        """
        # Try to get current git commit (so we know exactly which code made this data)
        try:
            repo = git.Repo(search_parent_directories=True)  # Open git repo
            commit_hash = repo.head.object.hexsha[:8]  # Get short commit ID
        except:
            commit_hash = "unknown (git not found)"  # If no git → safe fallback

        # Count total samples from all stocks
        total_samples = 0  # Start counter at 0
        stocks_list = []  # Empty list for stock names
        for folder in self.processed_dir.iterdir():  # Loop through all folders
            if (
                folder.is_dir() and (folder / "y.npy").exists()
            ):  # If it's a stock folder
                stocks_list.append(folder.name)  # Add stock name to list
                total_samples += len(np.load(folder / "y.npy"))  # Add number of samples

        # Build the manifest dictionary (like filling a form)
        manifest = {
            "project_name": "FinSight AI – Stock Prediction",  # Your project name
            "generated_on_utc": datetime.utcnow().strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),  # Current UTC time
            "python_version": platform.python_version(),  # Your Python version
            "git_commit": commit_hash,  # Code version
            "total_stocks": len(stocks_list),  # How many stocks we saved
            "stocks_included": stocks_list,  # List of stocks
            "total_training_samples": int(total_samples),  # Total clips
            "sequence_length": 20,  # 20-day lookback
            "label_horizon_days": 1,  # Predict next day
            "label_type": "binary (1 = price up tomorrow)",  # How labels work
            "note": "This data is ready for XGBoost/LightGBM training",  # Quick note
        }

        # Save as pretty JSON file
        manifest_path = self.processed_dir / "manifest.json"  # Where to save
        with open(manifest_path, "w", encoding="utf-8") as f:  # Open file
            json.dump(manifest, f, indent=2)  # Write nicely formatted JSON

        logger.info("manifest.json created!")
        print("\nMANIFEST CREATED → data/processed/manifest.json")
        print(json.dumps(manifest, indent=2))  # Show it on screen too
