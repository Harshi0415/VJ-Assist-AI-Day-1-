
import pandas as pd
from collections import Counter
from pathlib import Path
from model.predict import model, vectorizer, REVIEW_THRESHOLD

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"

# Map ticket dataset labels to the model's six training categories
CATEGORY_MAPPING = {
    "authentication": "account",
    "access": "account",
    "bug": "bug",
    "data issue": "technical",
    "performance": "technical",
    "server": "technical",
    "cloud": "technical",
    "database": "technical",
    "api": "technical",
    "deployment": "technical",
    "integration": "technical",
    "validation": "technical",
    "search": "technical",
    "billing": "billing",
    "payment": "billing",
    "feature": "feature request",
    "update": "feature request",
    "ui": "feature request"
}


def run_validation_analysis():
    if model is None or vectorizer is None:
        raise RuntimeError("Model artifacts are not available.")

    df = pd.read_csv(DATA_PATH)

    required = {"issue_text", "category"}
    if not required.issubset(df.columns):
        raise ValueError("Dataset must contain issue_text and category.")

    df = df.dropna(subset=["issue_text", "category"]).copy()

    # Normalize validation labels
    df["actual_label"] = (
        df["category"].astype(str).str.strip().str.lower()
        .map(CATEGORY_MAPPING)
    )

    # Ignore labels without a valid mapping
    df = df.dropna(subset=["actual_label"]).copy()

    if df.empty:
        raise ValueError("No validation rows have recognized categories.")

    texts = df["issue_text"].astype(str).tolist()
    actual = df["actual_label"].tolist()

    features = vectorizer.transform(texts)
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)

    confidence = probabilities.max(axis=1)
    correct = predictions == actual

    df["predicted_label"] = predictions
    df["confidence"] = confidence.round(4)
    df["correct"] = correct
    df["review_required"] = confidence < REVIEW_THRESHOLD

    class_wise = {}

    for category in sorted(set(actual)):
        mask = df["actual_label"] == category
        total = int(mask.sum())
        correct_count = int((correct & mask.to_numpy()).sum())

        class_wise[category] = {
            "total": total,
            "correct": correct_count,
            "accuracy": round(correct_count / total, 4)
        }

    incorrect = df[~df["correct"]]
    confusion_pairs = Counter(
        zip(incorrect["actual_label"], incorrect["predicted_label"])
    )

    return {
        "total_samples": len(df),
        "overall_accuracy": round(float(correct.mean()), 4),
        "low_confidence_count": int(df["review_required"].sum()),
        "class_wise_performance": class_wise,
        "top_misclassifications": [
            {
                "actual": actual_label,
                "predicted": predicted_label,
                "count": count
            }
            for (actual_label, predicted_label), count
            in confusion_pairs.most_common(5)
        ],
        "sample_misclassifications": incorrect[
            ["issue_text", "actual_label", "predicted_label", "confidence"]
        ].head(5).to_dict(orient="records")
    }
