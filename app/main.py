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


app = FastAPI(title="VJ Assist AI API")

# TODO: load CSV from data/tickets.csv

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "tickets.csv"
FEEDBACK_PATH = BASE_DIR / "data" / "feedback_log.csv"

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

class FeedbackRequest(BaseModel):
    ticket_text: str
    predicted_label: str
    confidence: float
    corrected_label: Optional[str] = None
    reviewer_notes: Optional[str] = None

@app.get("/health")
def health():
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
        result = predict_ticket_category(request.text)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/feedback")
def save_feedback(request: FeedbackRequest):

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

    return {
        "message": "Feedback saved successfully",
        "feedback": record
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
