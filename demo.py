"""
CLI Demo — Run sentiment analysis directly from terminal
Usage: python demo.py
"""

from app.sentiment_analyzer import SentimentAnalyzer

def main():
    print("=" * 55)
    print("   NLP Sentiment Analyzer — HuggingFace + PyTorch")
    print("   Author: Jagadeesh Thulasiraman")
    print("=" * 55)

    analyzer = SentimentAnalyzer()

    # --- Single Analysis ---
    print("\n[ Single Text Analysis ]")
    samples = [
        "This product exceeded all my expectations!",
        "Terrible experience, would not recommend.",
        "The delivery was fast but packaging was damaged.",
        "Absolutely love it, will buy again.",
        "Worst purchase I have ever made."
    ]
    for text in samples:
        result = analyzer.analyze(text)
        emoji = "✅" if result["label"] == "POSITIVE" else "❌"
        print(f"{emoji}  {result['label']} ({result['confidence']})  →  {text}")

    # --- Batch Analysis ---
    print("\n[ Batch Analysis ]")
    batch = [
        "Amazing quality and super fast shipping!",
        "It broke after one day. Very disappointed.",
        "Good value for the price.",
        "Not what I expected at all.",
        "Five stars, highly recommended!"
    ]
    results = analyzer.analyze_batch(batch)
    for r in results:
        print(f"  {r['label']:10s} {r['confidence']:8s}  {r['text']}")

    # --- Evaluation with Metrics ---
    print("\n[ Model Evaluation — Precision / Recall / F1 ]")
    eval_texts = [
        "I love this so much",
        "This is garbage",
        "Best thing ever",
        "Complete waste of money",
        "Really happy with this purchase",
        "Never buying this again"
    ]
    eval_labels = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"]
    metrics = analyzer.evaluate(eval_texts, eval_labels)
    print(f"  Accuracy : {metrics['accuracy']*100:.1f}%")
    print(f"  Precision: {metrics['precision']*100:.1f}%")
    print(f"  Recall   : {metrics['recall']*100:.1f}%")
    print(f"  F1 Score : {metrics['f1_score']*100:.1f}%")
    print(f"  Samples  : {metrics['correct']}/{metrics['total_samples']} correct")

    print("\n" + "=" * 55)
    print("  Run API: uvicorn app.main:app --reload")
    print("  Docs:    http://localhost:8000/docs")
    print("=" * 55)

if __name__ == "__main__":
    main()
