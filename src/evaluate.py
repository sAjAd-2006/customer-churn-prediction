import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from preprocess import load_and_preprocess_data


MODEL_PATH = Path("models/best_model.joblib")
METRICS_PATH = Path("results/metrics.json")
CONFUSION_MATRIX_PATH = Path("results/confusion_matrix.png")
THRESHOLD = 0.35


def main():
    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test, _ = load_and_preprocess_data()

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "threshold": THRESHOLD,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump({key: round(value, 4) for key, value in metrics.items()}, file, indent=4)

    matrix = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["No Churn", "Churn"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - Threshold {THRESHOLD}")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()

    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")
    print("Evaluation metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    main()
