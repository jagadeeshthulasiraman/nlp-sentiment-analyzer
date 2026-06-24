"""
FastAPI REST API for Sentiment Analysis
Exposes endpoints for single and batch text classification
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import time

from app.sentiment_analyzer import SentimentAnalyzer

app = FastAPI(
    title="NLP Sentiment Analyzer API",
    description="REST API for sentiment analysis using HuggingFace Transformers + PyTorch",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
analyzer = SentimentAnalyzer()


# --- Request / Response Models ---

class TextRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {"text": "This product is absolutely amazing!"}
        }

class BatchRequest(BaseModel):
    texts: List[str]

    class Config:
        json_schema_extra = {
            "example": {"texts": ["Great experience!", "Terrible service.", "It was okay."]}
        }

class EvaluateRequest(BaseModel):
    texts: List[str]
    labels: List[str]


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "project": "NLP Sentiment Analyzer",
        "author": "Jagadeesh Thulasiraman",
        "model": "distilbert-base-uncased-finetuned-sst-2-english",
        "framework": "HuggingFace Transformers + PyTorch",
        "endpoints": ["/analyze", "/analyze/batch", "/evaluate", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/analyze")
def analyze_single(request: TextRequest):
    """Analyze sentiment of a single text."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    start = time.time()
    result = analyzer.analyze(request.text)
    result["latency_ms"] = round((time.time() - start) * 1000, 2)
    return result

@app.post("/analyze/batch")
def analyze_batch(request: BatchRequest):
    """Analyze sentiment of multiple texts in one call."""
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    start = time.time()
    results = analyzer.analyze_batch(request.texts)
    return {
        "results": results,
        "total": len(results),
        "latency_ms": round((time.time() - start) * 1000, 2)
    }

@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    """Evaluate model on labeled dataset. Returns precision, recall, F1."""
    if len(request.texts) != len(request.labels):
        raise HTTPException(status_code=400, detail="texts and labels must be same length")
    valid_labels = {"POSITIVE", "NEGATIVE"}
    for l in request.labels:
        if l.upper() not in valid_labels:
            raise HTTPException(status_code=400, detail=f"Invalid label: {l}. Use POSITIVE or NEGATIVE")
    metrics = analyzer.evaluate(request.texts, [l.upper() for l in request.labels])
    return metrics
