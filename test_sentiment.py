"""
Unit Tests for Sentiment Analyzer
Run: pytest tests/
"""

import pytest
from app.sentiment_analyzer import SentimentAnalyzer


@pytest.fixture(scope="module")
def analyzer():
    return SentimentAnalyzer()


def test_positive_sentiment(analyzer):
    result = analyzer.analyze("I absolutely love this product!")
    assert result["label"] == "POSITIVE"
    assert result["score"] > 0.9


def test_negative_sentiment(analyzer):
    result = analyzer.analyze("This is the worst experience ever.")
    assert result["label"] == "NEGATIVE"
    assert result["score"] > 0.9


def test_empty_text(analyzer):
    result = analyzer.analyze("")
    assert result["label"] == "UNKNOWN"


def test_batch_analysis(analyzer):
    texts = ["Great product!", "Terrible quality.", "I love it!"]
    results = analyzer.analyze_batch(texts)
    assert len(results) == 3
    assert results[0]["label"] == "POSITIVE"
    assert results[1]["label"] == "NEGATIVE"


def test_evaluation_metrics(analyzer):
    texts = ["I love this", "I hate this", "Amazing!", "Awful experience"]
    labels = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"]
    metrics = analyzer.evaluate(texts, labels)
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert metrics["accuracy"] >= 0.5


def test_long_text_truncation(analyzer):
    long_text = "good " * 300
    result = analyzer.analyze(long_text)
    assert result["label"] in ["POSITIVE", "NEGATIVE"]
