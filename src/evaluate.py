"""Test the saved models on the test split and draw the charts.

Outputs:
  reports/model_comparison.csv      one row per model
  reports/figures/confusion_*.png   confusion matrix for each model
  reports/figures/model_comparison.png  accuracy and F1 bar chart
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    COMPARISON_CSV,
    FIGURES_DIR,
    MODEL_INFO,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_CSV,
    VECTORIZER,
)

import joblib


def joblib_load(file_name):
    """Load one saved file from the models folder."""
    return joblib.load(MODELS_DIR / file_name)


def main() -> None:
    """Compute the scores and save the charts."""
    test_df = pd.read_csv(TEST_CSV)
    vectorizer = joblib_load(VECTORIZER)
    X_test = vectorizer.transform(test_df["content"].astype(str))
    y_test = test_df["label"].to_numpy()

    with open(MODELS_DIR / MODEL_INFO, encoding="utf-8") as handle:
        info = json.load(handle)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for key, meta in info["models"].items():
        model = joblib_load(meta["file"])
        y_pred = model.predict(X_test)

        row = {
            "model": meta["name"],
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "cv_f1": meta.get("cv_f1", ""),
            "best_params": str(meta.get("best_params", "")),
        }
        rows.append(row)

        matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
        plt.figure(figsize=(4.2, 3.4))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["FAKE", "REAL"],
            yticklabels=["FAKE", "REAL"],
        )
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title("Confusion matrix - " + meta["name"])
        plt.tight_layout()
        safe_name = meta["name"].lower().replace(" ", "_")
        plt.savefig(FIGURES_DIR / ("confusion_" + safe_name + ".png"), dpi=130)
        plt.close()

        print(meta["name"], "-> accuracy", row["accuracy"], "| F1", row["f1"])

    table = pd.DataFrame(rows)
    table.to_csv(COMPARISON_CSV, index=False)
    print(table.to_string(index=False))

    bottom = max(0.90, float(table[["accuracy", "f1"]].min().min()) - 0.02)
    plt.figure(figsize=(6.5, 3.6))
    table.set_index("model")[["accuracy", "f1"]].plot(kind="bar", ax=plt.gca())
    plt.ylim(bottom, 1.001)
    plt.ylabel("score")
    plt.title("Model comparison on the test set")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=130)
    plt.close()

    print()
    print("Saved", COMPARISON_CSV)
    print("Saved the figures in reports/figures/")


if __name__ == "__main__":
    main()
