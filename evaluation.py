
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

# Project report directory
BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"


def evaluate_model(y_true, y_pred, labels):
    """
    Evaluate a classification model.

    Parameters:
        y_true: Actual category labels
        y_pred: Predicted category labels
        labels: List of all category names

    Returns:
        Dictionary containing evaluation metrics
        and confusion matrix.
    """

    # 1. Calculate overall metrics
    accuracy = accuracy_score(y_true, y_pred)

    # 2. Calculate per-class metrics
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    # 3. Prepare per-class performance
    per_class_metrics = {}

    for i, label in enumerate(labels):
        per_class_metrics[label] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1_score": round(float(f1[i]), 4),
            "support": int(support[i])
        }

    # 4. Calculate macro metrics
    macro_precision = precision_recall_fscore_support(
        y_true, y_pred, labels=labels,
        average="macro", zero_division=0
    )[0]

    macro_recall = precision_recall_fscore_support(
        y_true, y_pred, labels=labels,
        average="macro", zero_division=0
    )[1]

    macro_f1 = precision_recall_fscore_support(
        y_true, y_pred, labels=labels,
        average="macro", zero_division=0
    )[2]

    # 5. Generate confusion matrix
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    confusion_data = {
        "labels": list(labels),
        "matrix": matrix.tolist()
    }

    # 6. Prepare evaluation result
    results = {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1_score": round(float(macro_f1), 4),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion_data
    }

    return results


def save_evaluation_report(results):
    """Save evaluation metrics and confusion matrix."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save overall and per-class metrics
    metrics_path = REPORT_DIR / "metrics_latest.json"

    metrics_data = {
        key: value
        for key, value in results.items()
        if key != "confusion_matrix"
    }

    with open(metrics_path, "w") as file:
        json.dump(metrics_data, file, indent=4)

    # Save confusion matrix separately
    confusion_path = REPORT_DIR / "confusion_matrix.json"

    with open(confusion_path, "w") as file:
        json.dump(results["confusion_matrix"], file, indent=4)

    print("\nEvaluation reports saved successfully!")
    print("Metrics:", metrics_path)
    print("Confusion Matrix:", confusion_path)

