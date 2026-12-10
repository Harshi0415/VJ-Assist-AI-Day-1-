from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from pathlib import Path
from model.predict import predict_ticket_category
import csv
from datetime import datetime, timezone
from typing import Optional
from fastapi.responses import HTMLResponse
from validation_analysis import run_validation_analysis
from review_queue import add_to_review_queue
import json
from review_queue import load_review_queue, save_review_queue
import joblib
from model import predict
from model.retraining import retrain_model
from app.logger import logger
from app.config import CONFIG

app = FastAPI(title="VJ Assist AI API")

@app.on_event("startup")
def startup_event():
    logger.info("VJ Assist AI API started successfully")


@app.on_event("shutdown")
def shutdown_event():
    logger.info("VJ Assist AI API shutting down")



# TODO: load CSV from data/tickets.csv

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "tickets.csv"
FEEDBACK_PATH = BASE_DIR / "data" / "feedback_log.csv"
MODEL_REGISTRY_PATH = BASE_DIR / "metadata" / "model_registry.json"
ACTIVE_MODEL_PATH = BASE_DIR / "metadata" / "active_model.json"

df = pd.read_csv(CSV_PATH,dtype=str)
#df = pd.DataFrame()

class Ticket(BaseModel):
    ticket_id: str
    customer_name: str
    product: str
    issue_text: str
    priority: str
    category: str
    status: str
    created_at: str

class PredictionRequest(BaseModel):
    text: str

class BatchPredictionRequest(BaseModel):
    texts: list[str]   

class FeedbackRequest(BaseModel):
    ticket_text: str
    predicted_label: str
    confidence: float
    corrected_label: Optional[str] = None
    reviewer_notes: Optional[str] = None

@app.get("/health")
def health():
    logger.info("Health check endpoint accessed")

    return {
        "status": "ok", 
        "message": "VJ Assist Ai API is working",
        "tickets_loaded": len(df)
        }

@app.get("/tickets",response_model = list[Ticket])
def get_tickets():
    return df.to_dict(orient="records")

@app.get("/tickets/{ticket_id}",response_model = Ticket)
def get_ticket(ticket_id: str):
    #raise HTTPException(status_code=404, detail="Ticket not found")
    ticket = df[df["ticket_id"] == ticket_id] 
    if ticket.empty:
        raise HTTPException(
            status_code = 404,
            detail = "Ticket not found"
        )
    return ticket.iloc[0].to_dict()



@app.post("/predict")
def predict_ticket(request: PredictionRequest):
    try:
        # 1. Log incoming prediction request
        logger.info("Ticket prediction request received")

        result = predict_ticket_category(request.text)

        # 2. Log successful prediction
        logger.info(
            "Prediction completed: category=%s, confidence=%.4f",
            result["predicted_label"],
            result["confidence"]
        )

        # Day 6 review queue threshold
        review_threshold = CONFIG["review_threshold"]
        result["review_required"] = (
            result["confidence"] < review_threshold
        )

        if result["review_required"]:
            queue_record = add_to_review_queue(
                text=request.text,
                predicted_category=result["predicted_label"],
                confidence=result["confidence"],
                source="prediction"
            )

            result["review_status"] = "pending"
            result["review_ticket_id"] = queue_record["ticket_id"]

        else:
            result["review_status"] = "not_required"
            result["review_ticket_id"] = None

        return result

    except ValueError as error:
        # 3. Log validation errors
        logger.warning(
            "Prediction validation failed: %s", error
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        # 4. Log runtime errors with traceback
        logger.exception("Prediction runtime error")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    logger.info("Batch prediction request received")

    if not request.texts:
        raise HTTPException(
            status_code=400,
            detail="At least one ticket text is required"
        )

    if len(request.texts) > 50:
        raise HTTPException(
            status_code=400,
            detail="Maximum 50 tickets allowed per batch"
        )

    if any(not isinstance(text, str) or not text.strip()
           for text in request.texts):
        raise HTTPException(
            status_code=400,
            detail="Ticket texts cannot be empty"
        )

    results = []

    try:
        for index, ticket_text in enumerate(request.texts, start=1):
            result = predict_ticket_category(ticket_text)

            review_threshold = CONFIG["review_threshold"]
            result["review_required"] = (
                result["confidence"] < review_threshold
            )

            if result["review_required"]:
                queue_record = add_to_review_queue(
                    text=ticket_text,
                    predicted_category=result["predicted_label"],
                    confidence=result["confidence"],
                    source="batch_prediction"
                )

                result["review_status"] = "pending"
                result["review_ticket_id"] = queue_record["ticket_id"]
            else:
                result["review_status"] = "not_required"
                result["review_ticket_id"] = None

            results.append({
                "ticket_number": index,
                "text": ticket_text,
                "prediction": result
            })

        logger.info(
            "Batch prediction completed successfully: %s tickets",
            len(results)
        )

        return {
            "total_tickets": len(results),
            "successful_predictions": len(results),
            "results": results
        }

    except (ValueError, RuntimeError) as error:
        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/feedback")
def save_feedback(request: FeedbackRequest):

    logger.info("Reviewer feedback submission received")

    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "ticket_text": request.ticket_text,
        "predicted_label": request.predicted_label,
        "confidence": request.confidence,
        "corrected_label": request.corrected_label or "",
        "reviewer_notes": request.reviewer_notes or "",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    fieldnames = list(record.keys())
    file_exists = FEEDBACK_PATH.exists()

    with open(FEEDBACK_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)

    review_record = None

    # Queue disputed feedback for human review
    if (
        request.corrected_label
        and request.corrected_label.strip().lower()
        != request.predicted_label.strip().lower()
    ):
        review_record = add_to_review_queue(
            text=request.ticket_text,
            predicted_category=request.predicted_label,
            confidence=request.confidence,
            source="feedback",
            suggested_label=request.corrected_label.strip()
        )

    logger.info(
        "Feedback saved successfully. Review required: %s",
        review_record is not None
    )

    return {
        "message": "Feedback saved successfully",
        "feedback": record,
        "review_required": review_record is not None,
        "review_ticket_id": (
            review_record["ticket_id"] if review_record else None
        )
    }

@app.get("/analysis/summary")
def analysis_summary():
    try:
        return run_validation_analysis()
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=str(error))




@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():

    analysis = run_validation_analysis()

    class_rows = ""
    for category, details in analysis["class_wise_performance"].items():
        class_rows += f"""
        <tr>
            <td>{category}</td>
            <td>{details['total']}</td>
            <td>{details['correct']}</td>
            <td>{details['accuracy']:.2%}</td>
        </tr>
        """

    error_rows = ""
    for item in analysis["sample_misclassifications"]:
        error_rows += f"""
        <tr>
            <td>{item['issue_text']}</td>
            <td>{item['actual_label']}</td>
            <td>{item['predicted_label']}</td>
            <td>{item['confidence']}</td>
        </tr>
        """

    feedback_rows = ""
    if FEEDBACK_PATH.exists():
        with open(FEEDBACK_PATH, "r", encoding="utf-8") as file:
            records = list(csv.DictReader(file))[-5:]

        for record in reversed(records):
            feedback_rows += f"""
            <tr>
                <td>{record['ticket_text']}</td>
                <td>{record['predicted_label']}</td>
                <td>{record['corrected_label']}</td>
                <td>{record['confidence']}</td>
            </tr>
            """

    if not feedback_rows:
        feedback_rows = "<tr><td colspan='4'>No feedback recorded yet</td></tr>"

    return f"""
    <html>
    <head>
        <title>VJ Assist AI Dashboard</title>
        <style>
            body {{ font-family: Arial; margin: 30px; background: #f4f6f9; }}
            h1, h2 {{ color: #243b53; }}
            .card {{ background: white; padding: 20px; margin-bottom: 20px;
                     border-radius: 8px; }}
            table {{ width: 100%; border-collapse: collapse; background: white; }}
            th, td {{ padding: 10px; border: 1px solid #ddd; text-align: left; }}
            th {{ background: #243b53; color: white; }}
        </style>
    </head>
    <body>
        <h1>VJ Assist AI - Error Analysis Dashboard</h1>

        <div class="card">
            <h2>Model Summary</h2>
            <p>Total samples: {analysis['total_samples']}</p>
            <p>Overall accuracy: {analysis['overall_accuracy']:.2%}</p>
            <p>Low-confidence cases: {analysis['low_confidence_count']}</p>
        </div>

        <div class="card">
            <h2>Class-wise Performance</h2>
            <table>
                <tr><th>Category</th><th>Total</th><th>Correct</th><th>Accuracy</th></tr>
                {class_rows}
            </table>
        </div>

        <div class="card">
            <h2>Sample Misclassifications</h2>
            <table>
                <tr><th>Ticket</th><th>Actual</th><th>Predicted</th><th>Confidence</th></tr>
                {error_rows}
            </table>
        </div>

        <div class="card">
            <h2>Recent Reviewer Feedback</h2>
            <table>
                <tr><th>Ticket</th><th>Predicted</th><th>Corrected</th><th>Confidence</th></tr>
                {feedback_rows}
            </table>
        </div>
    </body>
    </html>
    """

class ReviewActionRequest(BaseModel):
    reviewer: str
    comment: Optional[str] = None
    corrected_label: Optional[str] = None




@app.get("/review-queue")
def get_review_queue():
    records = load_review_queue()

    return {
        "total": len(records),
        "records": records
    }


def update_review_status(ticket_id, request, new_status):
    records = load_review_queue()

    for record in records:
        if record["ticket_id"] == ticket_id:

            if record["status"] not in ["pending", "deferred"]:
                raise HTTPException(
                    status_code=400,
                    detail="This ticket has already been reviewed."
                )

            if new_status == "approved" and (
    not request.corrected_label
    or not request.corrected_label.strip()):
                raise HTTPException(
                status_code=400,
                detail="A valid corrected label is required for approval."
        )

            record["status"] = new_status
            record["reviewer"] = request.reviewer
            record["review_comment"] = request.comment
            record["reviewed_at"] = datetime.now(timezone.utc).isoformat()

            if new_status == "approved":
                record["suggested_label"] = request.corrected_label.strip()

            save_review_queue(records)

            return {
                "message": f"Ticket {new_status} successfully",
                "record": record
            }

    raise HTTPException(status_code=404, detail="Review ticket not found")


@app.post("/review-queue/{ticket_id}/approve")
def approve_review(ticket_id: str, request: ReviewActionRequest):
    return update_review_status(ticket_id, request, "approved")


@app.post("/review-queue/{ticket_id}/reject")
def reject_review(ticket_id: str, request: ReviewActionRequest):
    return update_review_status(ticket_id, request, "rejected")


@app.post("/review-queue/{ticket_id}/defer")
def defer_review(ticket_id: str, request: ReviewActionRequest):
    return update_review_status(ticket_id, request, "deferred")


@app.get("/models/versions")
def get_model_versions():
    with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as file:
        registry = json.load(file)

    return registry



@app.get("/models/active")
def get_active_model():
    logger.info("Active model information requested")

    try:
        with open(ACTIVE_MODEL_PATH, "r", encoding="utf-8") as file:
            active_metadata = json.load(file)

        with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as file:
            registry = json.load(file)

        active_version = active_metadata["active_version"]

        model_details = next(
            (
                version for version in registry["versions"]
                if version["version_id"] == active_version
            ),
            None
        )

        if model_details is None:
            raise HTTPException(
                status_code=404,
                detail="Active model not found in registry"
            )

        logger.info(
            "Active model information retrieved: %s",
            active_version
        )

        return {
            "active_version": active_version,
            "model_path": active_metadata["model_path"],
            "vectorizer_path": active_metadata["vectorizer_path"],
            "training_time": model_details.get("training_time"),
            "dataset_version": model_details.get("dataset_version"),
            "metrics_summary": model_details.get("metrics_summary", {}),
            "status": model_details.get("status")
        }

    except FileNotFoundError:
        logger.exception("Model metadata file not found")

        raise HTTPException(
            status_code=500,
            detail="Model metadata file not found"
        )



@app.post("/models/activate/{version_id}")
def activate_model(version_id: str):
    logger.info("Model activation requested: %s", version_id)

    with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as file:
        registry = json.load(file)

    selected_version = next(
        (
            version for version in registry["versions"]
            if version["version_id"] == version_id
        ),
        None
    )

    if selected_version is None:
        raise HTTPException(
            status_code=404,
            detail="Model version not found"
        )

    model_path = BASE_DIR / selected_version["model_path"]
    vectorizer_path = BASE_DIR / selected_version["vectorizer_path"]

    if not model_path.exists() or not vectorizer_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Model artifacts not found"
        )

    # Save previous active version
    previous_version = registry["active_version"]

    # Update active model metadata
    active_metadata = {
        "active_version": version_id,
        "model_path": selected_version["model_path"],
        "vectorizer_path": selected_version["vectorizer_path"]
    }

    with open(ACTIVE_MODEL_PATH, "w", encoding="utf-8") as file:
        json.dump(active_metadata, file, indent=4)

    # Reload model in prediction module
    try:
        predict.reload_active_model()
    except Exception as error:
        logger.exception("Model loading failed")
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {str(error)}"
        )

    # Update registry statuses
    for version in registry["versions"]:
        version["status"] = (
            "active" if version["version_id"] == version_id
            else "inactive"
        )

    registry["active_version"] = version_id

    with open(MODEL_REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    
    logger.info("Model activated successfully: %s", version_id)
    return {
        "message": "Model activated successfully",
        "previous_version": previous_version,
        "active_version": version_id
    }



@app.post("/models/retrain")
def retrain():
    logger.info("Model retraining requested")

    try:
        report = retrain_model()

        logger.info("Model retraining completed successfully")

        return {
            "message": "Model retraining completed",
            "report": report
        }

    except (ValueError, RuntimeError, FileNotFoundError) as error:
        logger.exception("Model retraining failed")

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
