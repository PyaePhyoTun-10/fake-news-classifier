"""Predict if one news article is REAL or FAKE.

This module connects the trained models to the web app. It does not import
streamlit, so the same function also works in a terminal.

Label rule of the whole project: 0 = FAKE, 1 = REAL.
"""

from __future__ import annotations

import functools
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    DEFAULT_MODEL,
    LABELS,
    MODELS_DIR,
    MODEL_INFO,
    MODEL_LR,
    MODEL_NB,
    MODEL_SVM,
    SIMILAR_INDEX,
    VECTORIZER,
)
from src.preprocess import clean_text, remove_reuters_tag

# Status names that the app shows in the status card
STATUS_FAKE = "FAKE"
STATUS_REAL = "REAL"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_NO_MODEL = "MODEL_UNAVAILABLE"

MODEL_FILES = {"lr": MODEL_LR, "svm": MODEL_SVM, "nb": MODEL_NB}
MODEL_NAMES = {
    "lr": "Logistic Regression",
    "svm": "Linear SVM",
    "nb": "Naive Bayes",
}

CACHE_TTL_SECONDS = 1800
MIN_TEXT_CHARS = 20
SHORT_TEXT_WORDS = 60

DISCLAIMER = (
    "This result comes from a statistical model trained on news articles from "
    "2016 and 2017. It is a study project for INFO 445, not a professional "
    "fact-check. Always read the original article and check other sources "
    "before you believe or share a story."
)


class ModelUnavailable(Exception):
    """Raised when the model files are not on this computer."""


@dataclass
class Keyword:
    """One word that pushed the model toward one label."""

    word: str
    direction: str  # "REAL" or "FAKE"
    weight: float


@dataclass
class SimilarArticle:
    """One training article that looks like the input."""

    excerpt: str
    label: str
    score: float


@dataclass
class PredictionResult:
    """Everything the app needs to draw one answer."""

    status: str
    label: str
    confidence: float
    confidence_label: str
    probabilities: Dict[str, float]
    model_key: str
    model_name: str
    summary: str
    keywords: List[Keyword] = field(default_factory=list)
    similar: List[SimilarArticle] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0
    warning: str = ""
    cached: bool = False


# --- Loading helpers --------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _load_joblib(file_name: str):
    """Load one joblib file from the models folder (once per process)."""
    path = MODELS_DIR / file_name
    if not path.exists():
        raise ModelUnavailable(
            "The model file " + file_name + " is missing. Run the training steps first."
        )
    return joblib.load(path)


@functools.lru_cache(maxsize=None)
def _load_info() -> dict:
    """Read models/model_info.json, or return an empty dictionary."""
    path = MODELS_DIR / MODEL_INFO
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def model_info() -> dict:
    """Return the training summary (dataset sizes, scores, date)."""
    return _load_info()


def model_names() -> Dict[str, str]:
    """Return the model keys and their friendly names."""
    return dict(MODEL_NAMES)


def available_models() -> List[str]:
    """Return the model keys whose file exists on this computer."""
    keys = []
    for key, file_name in MODEL_FILES.items():
        if (MODELS_DIR / file_name).exists():
            keys.append(key)
    return keys


def default_model_key() -> str:
    """Return the model that the app starts with."""
    keys = available_models()
    if DEFAULT_MODEL in keys:
        return DEFAULT_MODEL
    if keys:
        return keys[0]
    return DEFAULT_MODEL


def is_ready() -> bool:
    """True when the vectorizer and at least one model are present."""
    if not (MODELS_DIR / VECTORIZER).exists():
        return False
    return bool(available_models())


def model_metrics(model_key: str) -> dict:
    """Return accuracy, precision, recall and F1 for one model."""
    info = _load_info()
    models = info.get("models", {})
    if model_key in models:
        return models[model_key].get("test", {})
    return {}


def dataset_summary() -> dict:
    """Return the small training summary for the sidebar."""
    info = _load_info()
    return {
        "trained_at": info.get("trained_at", ""),
        "train": info.get("dataset", {}).get("train", 0),
        "test": info.get("dataset", {}).get("test", 0),
        "vocabulary": info.get("vectorizer", {}).get("vocabulary", 0),
    }


def _confidence_label(value: float) -> str:
    """Turn a probability into High, Medium or Low."""
    if value >= CONFIDENCE_HIGH:
        return "High"
    if value >= CONFIDENCE_MEDIUM:
        return "Medium"
    return "Low"


# --- Explanations -----------------------------------------------------------


def _linear_weights(model) -> Optional[np.ndarray]:
    """Return one weight per word, positive means REAL.

    The three models store the weights in different places, so this helper
    hides that difference from the rest of the programme.
    """
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_[0]).ravel()

    # CalibratedClassifierCV keeps several small copies of the base model
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if calibrated:
        weights = []
        for item in calibrated:
            base = getattr(item, "estimator", None) or getattr(item, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                weights.append(np.asarray(base.coef_[0]).ravel())
        if weights:
            return np.mean(weights, axis=0)

    # Multinomial Naive Bayes: the difference of the two log probabilities
    if hasattr(model, "feature_log_prob_"):
        log_prob = np.asarray(model.feature_log_prob_)
        if log_prob.shape[0] == 2:
            return log_prob[1] - log_prob[0]
    return None


def _top_keywords(vectorizer, weights: np.ndarray, row, limit: int) -> List[Keyword]:
    """Pick the words of this article that moved the prediction the most."""
    words = np.asarray(vectorizer.get_feature_names_out())
    values = row.toarray().ravel()
    used = np.flatnonzero(values)
    if used.size == 0:
        return []

    contribution = values[used] * weights[used]
    order = np.argsort(-np.abs(contribution))[:limit]

    keywords: List[Keyword] = []
    for position in order:
        contribution_value = float(contribution[position])
        keywords.append(
            Keyword(
                word=str(words[used[position]]),
                direction="REAL" if contribution_value > 0 else "FAKE",
                weight=round(abs(contribution_value), 5),
            )
        )
    return keywords


def _similar_articles(row, limit: int) -> List[SimilarArticle]:
    """Find the training articles that are closest to the input."""
    try:
        index = _load_joblib(SIMILAR_INDEX)
    except ModelUnavailable:
        return []

    matrix = index.get("matrix")
    if matrix is None:
        return []

    scores = cosine_similarity(row, matrix).ravel()
    order = np.argsort(-scores)[:limit]

    results: List[SimilarArticle] = []
    for position in order:
        label_value = int(index["labels"][position])
        results.append(
            SimilarArticle(
                excerpt=str(index["excerpts"][position]),
                label=LABELS.get(label_value, "UNKNOWN"),
                score=round(float(scores[position]), 3),
            )
        )
    return results


# --- Cache ------------------------------------------------------------------

_CACHE: Dict[tuple, tuple] = {}
_CACHE_LOCK = threading.Lock()


def clear_cache() -> int:
    """Remove every saved answer and return how many were removed."""
    with _CACHE_LOCK:
        removed = len(_CACHE)
        _CACHE.clear()
    return removed


def cache_size() -> int:
    """Return how many answers are saved right now."""
    with _CACHE_LOCK:
        return len(_CACHE)


def _cache_get(key: tuple) -> Optional[PredictionResult]:
    """Return a saved answer if it is younger than 30 minutes."""
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item is None:
            return None
        saved_at, result = item
        if time.time() - saved_at > CACHE_TTL_SECONDS:
            del _CACHE[key]
            return None
        return result


def _cache_put(key: tuple, result: PredictionResult) -> None:
    """Save one answer in the memory."""
    with _CACHE_LOCK:
        _CACHE[key] = (time.time(), result)


# --- Main function ----------------------------------------------------------


def predict_article(
    text: str,
    model_key: str = DEFAULT_MODEL,
    top_keywords: int = 6,
    top_similar: int = 3,
) -> PredictionResult:
    """Predict if one article is REAL or FAKE.

    Args:
        text: The article, the headline or the claim from the text box.
        model_key: "lr", "svm" or "nb".
        top_keywords: How many words to explain.
        top_similar: How many similar training articles to return.

    Returns:
        A PredictionResult with the label, the confidence and the reasons.

    Raises:
        ValueError: The text is empty or too short.
    """
    raw_text = str(text or "").strip()
    if not raw_text:
        raise ValueError("Please paste a news article or a headline first.")

    cleaned = clean_text(remove_reuters_tag(raw_text))
    if len(cleaned) < MIN_TEXT_CHARS:
        raise ValueError(
            "Please paste a longer article. The model needs at least a few words."
        )

    if model_key not in MODEL_FILES:
        model_key = default_model_key()

    vectorizer = _load_joblib(VECTORIZER)
    model = _load_joblib(MODEL_FILES[model_key])

    cache_key = (cleaned[:4000].casefold(), model_key, top_keywords, top_similar)
    cached = _cache_get(cache_key)
    if cached is not None:
        return PredictionResult(**{**cached.__dict__, "cached": True})

    row = vectorizer.transform([cleaned])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
    else:
        margin = float(model.decision_function(row)[0])
        probability_real = 1.0 / (1.0 + np.exp(-margin))
        probabilities = np.array([1.0 - probability_real, probability_real])

    predicted = int(model.predict(row)[0])
    label = LABELS.get(predicted, "UNKNOWN")
    confidence = float(probabilities[predicted])

    weights = _linear_weights(model)
    keywords = _top_keywords(vectorizer, weights, row, top_keywords) if weights is not None else []
    similar = _similar_articles(row, top_similar)

    word_count = len(cleaned.split())
    warning = ""
    if word_count < SHORT_TEXT_WORDS:
        warning = (
            "This text is short (" + str(word_count) + " words). The model is more "
            "reliable on a full article than on one sentence."
        )

    if confidence >= CONFIDENCE_HIGH:
        status = STATUS_FAKE if label == "FAKE" else STATUS_REAL
    else:
        status = STATUS_UNCERTAIN

    if status == STATUS_UNCERTAIN:
        summary = (
            "The model is not sure. The two labels are close, so this article "
            "does not look like the clear examples in the training data."
        )
    elif label == "FAKE":
        summary = (
            "The model reads this text as fake news. The words and the style are "
            "close to the fake articles in the training set."
        )
    else:
        summary = (
            "The model reads this text as real news. The words and the style are "
            "close to the real articles in the training set."
        )

    result = PredictionResult(
        status=status,
        label=label,
        confidence=confidence,
        confidence_label=_confidence_label(confidence),
        probabilities={
            "FAKE": round(float(probabilities[0]), 4),
            "REAL": round(float(probabilities[1]), 4),
        },
        model_key=model_key,
        model_name=MODEL_NAMES.get(model_key, model_key),
        summary=summary,
        keywords=keywords,
        similar=similar,
        word_count=word_count,
        char_count=len(cleaned),
        warning=warning,
        cached=False,
    )

    _cache_put(cache_key, result)
    return result


# --- Command line test ------------------------------------------------------


SAMPLE_TEXTS = [
    (
        "REAL sample",
        "WASHINGTON (Reuters) - The United States Senate on Thursday passed a "
        "spending bill that keeps the government open for two more weeks, after "
        "leaders of both parties agreed to a short delay in the debate over "
        "immigration and military spending.",
    ),
    (
        "FAKE sample",
        "You will not believe what this famous actor said about the president. "
        "The mainstream media is hiding the truth from you, and the doctors do "
        "not want you to know this simple trick that cures everything.",
    ),
]


def main() -> None:
    """Small test: python -m src.predict"""
    print("TruthGuard model test")
    print("Models found:", ", ".join(available_models()) or "none")
    summary = dataset_summary()
    print("Trained at:", summary["trained_at"] or "unknown")
    print("Training rows:", summary["train"])
    for key in available_models():
        print("  " + MODEL_NAMES[key] + ":", model_metrics(key))
    print()

    if not is_ready():
        print("The model files are missing. Run the training steps first.")
        return

    for name, text in SAMPLE_TEXTS:
        result = predict_article(text)
        print(name)
        print("  label:", result.label, "| confidence:", round(result.confidence, 3))
        print("  words:", result.word_count, "| signals:", [k.word for k in result.keywords])
        print()


if __name__ == "__main__":
    main()
