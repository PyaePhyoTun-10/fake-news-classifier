"""Train three classical models on the TF-IDF features.

Models: Multinomial Naive Bayes, Logistic Regression and Linear SVM.
A small grid search with 3-fold cross-validation picks the best setting.
Every model is tested on the test split, and a small summary is saved
in models/model_info.json for the app.
"""

import json
import random
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (
    DATA_RAW,
    FAKE_CSV,
    MODEL_INFO,
    MODEL_LR,
    MODEL_NB,
    MODEL_SVM,
    MODELS_DIR,
    RANDOM_SEED,
    SIMILAR_INDEX,
    SIMILAR_SAMPLE,
    TEST_CSV,
    TRAIN_CSV,
    TRUE_CSV,
    VAL_CSV,
    VECTORIZER,
)


def scores(y_true, y_pred) -> dict:
    """Return accuracy, precision, recall and F1 for one model."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
    }


def fit_with_grid(name, estimator, grid, X_train, y_train) -> dict:
    """Run a grid search and return the best estimator and a short report."""
    print(f"\n[{name}] grid search ...")
    start = time.time()
    search = GridSearchCV(estimator, grid, cv=3, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"[{name}] best params: {search.best_params_}")
    print(f"[{name}] cross-validation F1: {search.best_score_:.4f}")
    print(f"[{name}] finished in {time.time() - start:.0f} seconds")
    return {"best_estimator": search.best_estimator_, "best_params": search.best_params_, "cv_f1": round(float(search.best_score_), 4)}


def main() -> None:
    """Train, test and save the three models."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("Loading the split data ...")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    vectorizer = joblib.load(MODELS_DIR / VECTORIZER)
    X_train = vectorizer.transform(train_df["content"].astype(str))
    X_val = vectorizer.transform(val_df["content"].astype(str))
    X_test = vectorizer.transform(test_df["content"].astype(str))
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    print(f"Train matrix: {X_train.shape}")

    models = {}

    # 1. Multinomial Naive Bayes
    nb = fit_with_grid("Naive Bayes", MultinomialNB(), {"alpha": [0.1, 1.0]}, X_train, y_train)
    joblib.dump(nb["best_estimator"], MODELS_DIR / MODEL_NB)
    models["nb"] = {"name": "Naive Bayes", "file": MODEL_NB, **nb}

    # 2. Logistic Regression
    lr = fit_with_grid("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED), {"C": [1.0, 10.0]}, X_train, y_train)
    joblib.dump(lr["best_estimator"], MODELS_DIR / MODEL_LR)
    models["lr"] = {"name": "Logistic Regression", "file": MODEL_LR, **lr}

    # 3. Linear SVM, calibrated so that it can give a probability
    svm = fit_with_grid("Linear SVM", LinearSVC(random_state=RANDOM_SEED), {"C": [0.5, 1.0]}, X_train, y_train)
    calibrated = CalibratedClassifierCV(estimator=svm["best_estimator"], cv=3, method="sigmoid")
    print("[Linear SVM] calibrating probabilities ...")
    calibrated.fit(X_train, y_train)
    joblib.dump(calibrated, MODELS_DIR / MODEL_SVM)
    models["svm"] = {"name": "Linear SVM", "file": MODEL_SVM, **svm}

    # Validation and test scores for every model
    for key, info in models.items():
        model = info["best_estimator"] if key != "svm" else calibrated
        info["validation"] = scores(y_val, model.predict(X_val))
        info["test"] = scores(y_test, model.predict(X_test))
        print(f"[{info['name']}] test scores: {info['test']}")
        info.pop("best_estimator")

    # A small sample of training articles, used by the app to show
    # "similar articles" next to the prediction
    print("\nBuilding the similar-articles index ...")
    rng = np.random.default_rng(RANDOM_SEED)
    pick = rng.choice(len(train_df), size=min(SIMILAR_SAMPLE, len(train_df)), replace=False)
    joblib.dump(
        {
            "matrix": X_train[pick],
            "excerpts": [text[:240] for text in train_df["content"].iloc[pick]],
            "labels": train_df["label"].iloc[pick].tolist(),
        },
        MODELS_DIR / SIMILAR_INDEX,
    )

    info = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": {
            "raw_files": [TRUE_CSV.name, FAKE_CSV.name],
            "raw_real": 21417,
            "raw_fake": 23481,
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "vectorizer": {
            "file": VECTORIZER,
            "vocabulary": int(len(vectorizer.vocabulary_)),
            "config": {
                "max_features": 50000,
                "ngram_range": [1, 2],
                "min_df": 2,
            },
        },
        "models": {
            key: {k: v for k, v in value.items()}
            for key, value in models.items()
        },
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / MODEL_INFO, "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)

    print("\nSaved models/model_info.json")
    print("Done.")


if __name__ == "__main__":
    main()
