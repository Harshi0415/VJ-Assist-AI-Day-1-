
import joblib
from pathlib import Path

# Locate saved model artifacts
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACT_DIR / "vectorizer.pkl"

# Load artifacts once when this module is imported
model = None
vectorizer = None

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("ML model and vectorizer loaded successfully!")

except FileNotFoundError:
    print("Model artifacts not found. Run python train_model.py first.")


def predict_ticket_category(text):
    # 1. Validate input
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    # 2. Check whether model artifacts are available
    if model is None or vectorizer is None:
        raise RuntimeError(
            "Model artifacts are missing. Please train the model first."
        )

    # 3. Convert text into numerical features
    text_vector = vectorizer.transform([text.strip()])

    # 4. Predict category
    prediction = model.predict(text_vector)[0]

    # 5. Get probability scores
    probabilities = model.predict_proba(text_vector)[0]

    scores = {
        category: round(float(probability), 4)
        for category, probability in zip(model.classes_, probabilities)
    }

    confidence = round(float(max(probabilities)), 4)

    MANUAL_REVIEW_THRESHOLD = 0.60

    return {
    "predicted_label": str(prediction),
    "predicted_category": str(prediction),
    "confidence": confidence,
    "manual_review": confidence < MANUAL_REVIEW_THRESHOLD,
    "probabilities": scores
}