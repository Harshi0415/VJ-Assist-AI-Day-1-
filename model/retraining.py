
import json
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
QUEUE_PATH = BASE_DIR / "data" / "review_queue" / "review_queue.json"

REGISTRY_PATH = BASE_DIR / "metadata" / "model_registry.json"
ACTIVE_MODEL_PATH = BASE_DIR / "metadata" / "active_model.json"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def load_approved_feedback(original_labels):
    if not QUEUE_PATH.exists():
        return pd.DataFrame(columns=["model_text", "category"])

    with open(QUEUE_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    approved_records = []

    for record in records:
        if (
            record.get("status") == "approved"
            and record.get("suggested_label")
            and record.get("text")
        ):
            text = record["text"].strip()
            label = record["suggested_label"].strip()

            if label not in original_labels:
                raise ValueError(
                    f"Approved label '{label}' is not in the original categories."
                )

            if text:
                approved_records.append({
                    "model_text": text,
                    "category": label
                })

    return pd.DataFrame(
        approved_records,
        columns=["model_text", "category"]
    )


def get_next_version(registry):
    version_numbers = []

    for version in registry["versions"]:
        version_id = version["version_id"]

        if version_id.startswith("v") and version_id[1:].isdigit():
            version_numbers.append(int(version_id[1:]))

    next_number = max(version_numbers, default=0) + 1

    return f"v{next_number}"


def retrain_model():
    # 1. Load original dataset
    df = pd.read_csv(DATA_PATH)

    required_columns = ["model_text", "category"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df = df.dropna(subset=required_columns).copy()

    df["model_text"] = df["model_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[
        (df["model_text"] != "") &
        (df["category"] != "")
    ].copy()

    original_labels = set(df["category"].unique())

    # 2. Load approved reviewer corrections
    approved_df = load_approved_feedback(original_labels)

    # 3. Split original data for a fair comparison
    X = df["model_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # 4. Add approved feedback only to training data
    X_train_combined = pd.concat(
        [X_train, approved_df["model_text"]],
        ignore_index=True
    )

    y_train_combined = pd.concat(
        [y_train, approved_df["category"]],
        ignore_index=True
    )

    # 5. Load current model for comparison
    with open(ACTIVE_MODEL_PATH, "r", encoding="utf-8") as file:
        active_metadata = json.load(file)

    old_model = joblib.load(
        BASE_DIR / active_metadata["model_path"]
    )

    old_vectorizer = joblib.load(
        BASE_DIR / active_metadata["vectorizer_path"]
    )

    old_predictions = old_model.predict(
        old_vectorizer.transform(X_test)
    )

    old_metrics = {
        "accuracy": round(float(accuracy_score(y_test, old_predictions)), 4),
        "macro_f1": round(
            float(f1_score(y_test, old_predictions, average="macro", zero_division=0)),
            4
        )
    }

    # 6. Train new model
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )

    X_train_vectorized = vectorizer.fit_transform(X_train_combined)
    X_test_vectorized = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train_vectorized, y_train_combined)

    new_predictions = model.predict(X_test_vectorized)

    new_metrics = {
        "accuracy": round(float(accuracy_score(y_test, new_predictions)), 4),
        "macro_f1": round(
            float(f1_score(y_test, new_predictions, average="macro", zero_division=0)),
            4
        )
    }

    # 7. Generate a new version
    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        registry = json.load(file)

    version_id = get_next_version(registry)

    model_path = MODELS_DIR / f"{version_id}_model.pkl"
    vectorizer_path = MODELS_DIR / f"{version_id}_vectorizer.pkl"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 8. Save new artifacts without overwriting old model
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    training_time = datetime.now(timezone.utc).isoformat()

    version_record = {
        "version_id": version_id,
        "training_time": training_time,
        "dataset_version": f"processed_tickets+{len(approved_df)}_approved_feedback",
        "model_path": str(model_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "vectorizer_path": str(vectorizer_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "metrics_summary": {
            "old_model": old_metrics,
            "new_model": new_metrics,
            "validation_samples": len(X_test),
            "approved_feedback_samples": len(approved_df)
        },
        "status": "inactive"
    }

    registry["versions"].append(version_record)

    # Keep the existing active version unchanged
    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    # 9. Save retraining report
    report = {
        "version_id": version_id,
        "training_time": training_time,
        "original_training_samples": len(X_train),
        "approved_feedback_samples": len(approved_df),
        "total_training_samples": len(X_train_combined),
        "validation_samples": len(X_test),
        "old_metrics": old_metrics,
        "new_metrics": new_metrics,
        "active_version": registry["active_version"],
        "activation_status": "not activated"
    }

    report_path = REPORTS_DIR / f"retraining_report_{version_id}.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
