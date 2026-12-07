from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from pathlib import Path
from model.predict import predict_ticket_category
app = FastAPI(title="VJ Assist AI API")

# TODO: load CSV from data/tickets.csv

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "tickets.csv"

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