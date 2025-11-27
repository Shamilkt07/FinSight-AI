import os

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


class Settings:
    # API KEYS
    FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
    ALPHAVANTAGE_KEY = os.getenv("ALPHAVANTAGE_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # APP CONFIG
    APP_ENV = os.getenv("APP_ENV", "development")
    SECRET_KEY = os.getenv("SECRET_KEY", "default_secret")

    # MODEL + PIPELINE CONFIG
    MODEL_REGISTRY_PATH = os.getenv("MODEL_REGISTRY_PATH", "models/")
    PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", "0.1.0")
    PYTHON_VERSION = os.getenv("PYTHON_VERSION", "3.10")

    # STREAMING CONFIG
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    TICKERS = os.getenv("TICKERS", "AAPL").split(",")
    CANDLE_INTERVAL = os.getenv("CANDLE_INTERVAL", "1m")


# Global settings object to use everywhere in the project
settings = Settings()
