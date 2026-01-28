# src/nlp/sentiment_engine.py
"""
Day 7: FinBERT Sentiment Engine (FIXED)
Loads pretrained FinBERT once, predicts sentiment, returns normalized signal
"""

import logging
from typing import Dict

from transformers import pipeline

logger = logging.getLogger(__name__)


class SentimentEngine:
    _instance = None
    _pipeline = None

    def __new__(cls):
        """Singleton Pattern: Ensure we load the heavy model only ONCE"""
        if cls._instance is None:
            cls._instance = super(SentimentEngine, cls).__new__(cls)
            cls._initialize_pipeline()
        return cls._instance

    @classmethod
    def _initialize_pipeline(cls):
        """Loads FinBERT. This takes 5-10 seconds."""
        try:
            logger.info("Loading FinBERT model (ProsusAI/finbert)...")
            # FIX: Use top_k=None to ensure we get ALL scores (Pos, Neg, Neu)
            cls._pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
                top_k=None,  # <--- THIS IS THE FIX
            )
            logger.info("✅ FinBERT model loaded successfully.")
        except Exception as e:
            logger.error("Failed to load FinBERT", exc_info=True)
            raise RuntimeError(f"FinBERT load failed: {str(e)}") from e

    def predict_sentiment(self, text: str) -> Dict:
        """Predict sentiment for a single text"""
        if not text or len(text.strip()) < 5:
            return {"label": "neutral", "confidence": 0.0, "signal": 0}

        try:
            # Run inference
            # Output format with top_k=None is: [[{'label': 'A', 'score': 0.9}, ...]]
            raw_output = self._pipeline(text)

            # Get the inner list
            scores_list = raw_output[0] if isinstance(raw_output, list) else raw_output

            # Sort to find the highest score
            sorted_result = sorted(scores_list, key=lambda x: x["score"], reverse=True)
            top_result = sorted_result[0]

            label = top_result["label"]
            confidence = top_result["score"]
            signal = self.normalize_sentiment(label)

            return {
                "label": label,
                "confidence": round(confidence, 4),
                "signal": signal,
            }
        except Exception as e:
            logger.error(f"Sentiment failed for text: {text[:20]}...", exc_info=True)
            # Log the actual output format for debugging
            logger.error(
                f"Debug Info - Raw Output Type: {type(raw_output) if 'raw_output' in locals() else 'Unknown'}"
            )
            return {"label": "neutral", "confidence": 0.0, "signal": 0}

    def normalize_sentiment(self, label: str) -> int:
        """Convert label to numeric signal (+1, 0, -1)"""
        mapping = {"positive": 1, "neutral": 0, "negative": -1}
        return mapping.get(label.lower(), 0)


# Public Helper Function
def analyze_sentiment(text: str) -> Dict:
    engine = SentimentEngine()
    return engine.predict_sentiment(text)


if __name__ == "__main__":
    # Test Run
    print(analyze_sentiment("Profits are up 50% this quarter!"))
