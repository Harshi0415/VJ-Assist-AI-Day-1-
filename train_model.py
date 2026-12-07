
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from evaluation import evaluate_model, save_evaluation_report
from experiment_tracker import log_experiment
# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACT_DIR / "vectorizer.pkl"


def train_model():
    # 1. Load processed dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Validate required columns
    required_columns = ["model_text", "category"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # 3. Remove empty text and missing labels
    df = df.dropna(subset=["model_text", "category"])
    df["model_text"] = df["model_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[
        (df["model_text"] != "") &
        (df["category"] != "")
    ].copy()

    # 4. Separate input and target
    X = df["model_text"]
    y = df["category"]

    # 5. Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # 6. Convert text into numerical features
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )

    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    # 7. Train Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train_vectorized, y_train)

    # 8. Evaluate model
    predictions = model.predict(X_test_vectorized)

    # Evaluate the trained model
    results = evaluate_model(
    y_true=y_test,
    y_pred=predictions,
    labels=model.classes_
)


    print("\nModel Training Completed!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    '''print("\nAccuracy:", accuracy_score(y_test, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=model.classes_,
            zero_division=0
        )
    )'''
    print("\nEvaluation Results:")
    print("Accuracy:", results["accuracy"])
    print("Macro Precision:", results["macro_precision"])
    print("Macro Recall:", results["macro_recall"])
    print("Macro F1 Score:", results["macro_f1_score"])

    print("\nPer-Class Metrics:")
    for category, metrics in results["per_class_metrics"].items():
        print(category, metrics)

# Save evaluation reports
    save_evaluation_report(results)
    # Save this training run in experiment history
    log_experiment(
    model_name="LogisticRegression + TF-IDF",
    dataset_size=len(df),
    metrics=results,
    notes="Day 4 baseline model evaluation"
)


    # 9. Save model and vectorizer
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("\nModel saved:", MODEL_PATH)
    print("Vectorizer saved:", VECTORIZER_PATH)


if __name__ == "__main__":
    train_model()
