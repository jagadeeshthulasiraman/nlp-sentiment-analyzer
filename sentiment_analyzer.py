"""
Sentiment Analyzer using HuggingFace Transformers
Built for NLP text classification tasks
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List, Dict


class SentimentAnalyzer:
    """
    Sentiment Analysis using pre-trained HuggingFace Transformer model.
    Classifies text as POSITIVE or NEGATIVE with confidence scores.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        """
        Initialize the sentiment analyzer with a pre-trained model.

        Args:
            model_name: HuggingFace model identifier
        """
        print(f"Loading model: {model_name}")
        self.model_name = model_name
        self.device = 0 if torch.cuda.is_available() else -1
        self.pipeline = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=self.device
        )
        print("Model loaded successfully!")

    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment of a single text.

        Args:
            text: Input text string

        Returns:
            dict with label (POSITIVE/NEGATIVE) and confidence score
        """
        if not text or not text.strip():
            return {"label": "UNKNOWN", "score": 0.0, "text": text}

        result = self.pipeline(text[:512])[0]  # Truncate to model max length
        return {
            "text": text,
            "label": result["label"],
            "score": round(result["score"], 4),
            "confidence": f"{result['score']*100:.1f}%"
        }

    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """
        Analyze sentiment of multiple texts.

        Args:
            texts: List of input text strings

        Returns:
            List of dicts with sentiment results
        """
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict:
        """
        Evaluate model performance on labeled data.
        Computes precision, recall, and F1-score.

        Args:
            texts: List of input texts
            labels: Ground truth labels (POSITIVE/NEGATIVE)

        Returns:
            dict with precision, recall, f1, accuracy metrics
        """
        predictions = self.analyze_batch(texts)
        pred_labels = [p["label"] for p in predictions]

        # Compute metrics manually
        tp = sum(1 for p, l in zip(pred_labels, labels) if p == "POSITIVE" and l == "POSITIVE")
        fp = sum(1 for p, l in zip(pred_labels, labels) if p == "POSITIVE" and l == "NEGATIVE")
        tn = sum(1 for p, l in zip(pred_labels, labels) if p == "NEGATIVE" and l == "NEGATIVE")
        fn = sum(1 for p, l in zip(pred_labels, labels) if p == "NEGATIVE" and l == "POSITIVE")

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy  = (tp + tn) / len(labels) if labels else 0

        return {
            "accuracy":  round(accuracy, 4),
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1_score":  round(f1, 4),
            "total_samples": len(labels),
            "correct": tp + tn
        }
