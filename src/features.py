"""Build the TF-IDF features.

The vectorizer is fitted on the TRAIN set only. This avoids data leakage.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    MODELS_DIR,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
    TRAIN_CSV,
    VAL_CSV,
    VECTORIZER,
    TEST_CSV,
)


def build_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer with the settings from config.py."""
    return TfidfVectorizer(
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        stop_words="english",
    )


def make_features() -> None:
    """Fit the vectorizer on train and save it for the models."""
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    vectorizer = build_vectorizer()
    vectorizer.fit(train_df["content"].astype(str))

    X_train = vectorizer.transform(train_df["content"].astype(str))
    X_val = vectorizer.transform(val_df["content"].astype(str))
    X_test = vectorizer.transform(test_df["content"].astype(str))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / VECTORIZER)

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Train features: {X_train.shape}")
    print(f"Validation features: {X_val.shape}")
    print(f"Test features: {X_test.shape}")


if __name__ == "__main__":
    make_features()
