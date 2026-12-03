
"""
VJ Assist AI - Day 2 API

How to run:
1. Activate virtual environment.
2. Run preprocessing:
   python preprocess.py
3. Start the API:
   uvicorn app:app --reload --port 8001
4. Open:
   http://127.0.0.1:8001/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pandas as pd


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Processed dataset path
CSV_PATH = BASE_DIR / "data" / "processed_tickets.csv"


# Initialize FastAPI
app = FastAPI(
    title="VJ Assist AI - Day 2 API",
    description="Preview preprocessed support tickets",
    version="1.0"
)


# Pydantic response model
class TicketPreview(BaseModel):
    ticket_id: str
    subject: str
    description: str
    priority: str
    channel: str
    category: str
    model_text: str
    text_length: int
    word_count: int
    has_urgent_words: bool


@app.get("/")
def home():
    return {
        "message": "VJ Assist AI Day 2 API is running"
    }


@app.get("/tickets/preview", response_model=list[TicketPreview])
def preview_tickets():

    # Check whether processed CSV exists
    if not CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Processed dataset not found. Run python preprocess.py first."
        )

    # Load processed dataset
    df = pd.read_csv(CSV_PATH)

    # Return first 10 records
    records = df.head(10).to_dict(orient="records")

    return records
