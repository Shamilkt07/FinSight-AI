import pytest

from src.nlp.sentiment_engine import analyze_sentiment


# Test 1: Positive Case
def test_positive_sentiment():
    text = "Company reports record-breaking profits and strong growth."
    result = analyze_sentiment(text)

    assert result["label"] == "positive"
    assert result["signal"] == 1
    # We don't test exact confidence (e.g. 0.95) because it changes slightly between versions
    assert result["confidence"] > 0.5


# Test 2: Negative Case
def test_negative_sentiment():
    text = "Stock plummets due to bankruptcy fears and huge losses."
    result = analyze_sentiment(text)

    assert result["label"] == "negative"
    assert result["signal"] == -1


# Test 3: Edge Case (Empty Input)
def test_empty_input():
    # Should handle empty string gracefully without crashing
    result = analyze_sentiment("")
    assert result["label"] == "neutral"
    assert result["signal"] == 0
