
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent

QUEUE_PATH = BASE_DIR / "data" / "review_queue" / "review_queue.json"


def load_review_queue():
    QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not QUEUE_PATH.exists():
        return []

    with open(QUEUE_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Review queue must contain a JSON list.")

    return records


def save_review_queue(records):
    QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(QUEUE_PATH, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)


def add_to_review_queue(
    text,
    predicted_category,
    confidence,
    source="prediction",
    suggested_label=None,
    ticket_id=None
):
    records = load_review_queue()

    record = {
        "ticket_id": ticket_id or f"REV-{uuid.uuid4().hex[:8].upper()}",
        "text": text,
        "predicted_category": predicted_category,
        "confidence": round(float(confidence), 4),
        "source": source,
        "suggested_label": suggested_label,
        "status": "pending",
        "reviewer": None,
        "review_comment": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reviewed_at": None
    }

    records.append(record)
    save_review_queue(records)

    return record
