'''
import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACT_DIR / "vectorizer.pkl"

REVIEW_THRESHOLD = 0.60
TOP_FEATURES_COUNT = 5

model = None
vectorizer = None

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("ML model and vectorizer loaded successfully!")
except FileNotFoundError:
    print("Model artifacts not found. Run python train_model.py first.")'''


import json
import joblib
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ACTIVE_MODEL_PATH = BASE_DIR / "metadata" / "active_model.json"

REVIEW_THRESHOLD = 0.60
TOP_FEATURES_COUNT = 5

model = None
vectorizer = None


def reload_active_model():
    global model, vectorizer

    with open(ACTIVE_MODEL_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model_path = BASE_DIR / metadata["model_path"]
    vectorizer_path = BASE_DIR / metadata["vectorizer_path"]

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    print(
        f"Active model {metadata['active_version']} loaded successfully!"
    )


try:
    reload_active_model()
except FileNotFoundError:
    print("Model artifacts not found. Train the model first.")




def get_prediction_explanation(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    if model is None or vectorizer is None:
        raise RuntimeError("Model artifacts are missing. Train the model first.")

    text_vector = vectorizer.transform([text.strip()])
    probabilities = model.predict_proba(text_vector)[0]

    predicted_index = int(np.argmax(probabilities))
    prediction = model.classes_[predicted_index]
    confidence = round(float(probabilities[predicted_index]), 4)

    feature_names = vectorizer.get_feature_names_out()
    feature_values = text_vector.toarray()[0]

    # Logistic Regression contribution for predicted class
    coefficients = model.coef_[predicted_index]
    contributions = feature_values * coefficients

    top_indices = np.argsort(contributions)[::-1]

    top_features = []
    for index in top_indices:
        if contributions[index] <= 0:
            continue

        top_features.append({
            "token": str(feature_names[index]),
            "importance": round(float(contributions[index]), 4)
        })

        if len(top_features) == TOP_FEATURES_COUNT:
            break

    scores = {
        str(category): round(float(probability), 4)
        for category, probability in zip(model.classes_, probabilities)
    }

    return {
        "predicted_label": str(prediction),
        "confidence": confidence,
        "review_required": confidence < REVIEW_THRESHOLD,
        "top_features": top_features,
        "probabilities": scores
    }


def predict_ticket_category(text):
    return get_prediction_explanation(text)
