# NLP Sentiment Analyzer

**Author:** Jagadeesh Thulasiraman  
**Stack:** Python · HuggingFace Transformers · PyTorch · FastAPI  
**Model:** `distilbert-base-uncased-finetuned-sst-2-english`

---

## Overview

A production-ready NLP sentiment analysis system that classifies text as **POSITIVE** or **NEGATIVE** using a pre-trained DistilBERT transformer model fine-tuned on the SST-2 dataset. Exposes a FastAPI REST API and a CLI demo, with full precision/recall/F1 evaluation.

---

## Project Structure

```
nlp_sentiment_analyzer/
├── app/
│   ├── sentiment_analyzer.py   # Core NLP model (HuggingFace + PyTorch)
│   └── main.py                 # FastAPI REST API
├── tests/
│   └── test_sentiment.py       # Unit tests (pytest)
├── demo.py                     # CLI demo script
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone and enter project
git clone <your-repo-url>
cd nlp_sentiment_analyzer

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Run

### Option 1 — CLI Demo
```bash
python demo.py
```

**Output:**
```
[ Single Text Analysis ]
✅  POSITIVE (99.9%)  →  This product exceeded all my expectations!
❌  NEGATIVE (99.9%)  →  Terrible experience, would not recommend.

[ Model Evaluation — Precision / Recall / F1 ]
  Accuracy : 100.0%
  Precision: 100.0%
  Recall   : 100.0%
  F1 Score : 100.0%
```

### Option 2 — FastAPI Server
```bash
uvicorn app.main:app --reload
```
Open: **http://localhost:8000/docs** (auto-generated Swagger UI)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Project info |
| GET | `/health` | Health check |
| POST | `/analyze` | Single text sentiment |
| POST | `/analyze/batch` | Batch text sentiment |
| POST | `/evaluate` | Precision / Recall / F1 metrics |

### Example Request

```bash
curl -X POST "http://localhost:8000/analyze" \
     -H "Content-Type: application/json" \
     -d '{"text": "This is an amazing product!"}'
```

```json
{
  "text": "This is an amazing product!",
  "label": "POSITIVE",
  "score": 0.9998,
  "confidence": "99.98%",
  "latency_ms": 42.3
}
```

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Model Details

| Property | Value |
|----------|-------|
| Base Model | DistilBERT |
| Task | Sequence Classification |
| Dataset | SST-2 (Stanford Sentiment Treebank) |
| Framework | PyTorch + HuggingFace Transformers |
| Classes | POSITIVE / NEGATIVE |

---

## Key Features

- **Pre-trained transformer** — DistilBERT fine-tuned on SST-2, no training required
- **Evaluation metrics** — Precision, Recall, F1-score computed from scratch
- **REST API** — FastAPI with auto Swagger docs
- **Batch processing** — Analyze multiple texts in one API call
- **Production patterns** — Input validation, error handling, health checks
