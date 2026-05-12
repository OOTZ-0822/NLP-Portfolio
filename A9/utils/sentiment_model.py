from functools import lru_cache
from typing import Dict

import torch
from transformers import pipeline


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
TASK_NAME = "sentiment-analysis"
NEUTRAL_CONFIDENCE_THRESHOLD = 0.55


@lru_cache(maxsize=1)
def load_model():
    """Load the Hugging Face sentiment pipeline once and reuse it."""
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        task=TASK_NAME,
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
    )


def _normalize_label(label: str, score: float) -> str:
    """Convert model labels to Positive / Negative / Neutral."""
    raw = str(label).strip().lower()

    label_map = {
        "positive": "Positive",
        "pos": "Positive",
        "label_2": "Positive",
        "5 stars": "Positive",
        "4 stars": "Positive",
        "negative": "Negative",
        "neg": "Negative",
        "label_0": "Negative",
        "1 star": "Negative",
        "2 stars": "Negative",
        "neutral": "Neutral",
        "neu": "Neutral",
        "label_1": "Neutral",
        "3 stars": "Neutral",
    }

    normalized = label_map.get(raw, label.strip().title())
    if normalized not in {"Positive", "Negative", "Neutral"}:
        normalized = "Neutral"

    # Some sentiment models do not emit Neutral. Low-confidence positive/negative
    # predictions are mapped to Neutral for a friendlier classroom demo.
    if normalized in {"Positive", "Negative"} and score < NEUTRAL_CONFIDENCE_THRESHOLD:
        return "Neutral"

    return normalized


def predict_sentiment(text: str) -> Dict[str, float | str]:
    """Predict sentiment for one text and return label plus confidence score."""
    clean_text = (text or "").strip()
    if not clean_text:
        return {"label": "Neutral", "score": 0.0}

    model = load_model()
    result = model(clean_text, truncation=True, max_length=256)[0]
    score = float(result.get("score", 0.0))
    label = _normalize_label(result.get("label", "Neutral"), score)

    return {
        "label": label,
        "score": score,
    }
