import hashlib
import time

from fastapi import Depends, FastAPI, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from database import Prediction, get_db, init_db
from src.predict import predict_spam

init_db()

app = FastAPI(title="Email Spam Detector API")


class Email(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(email: Email, db: Session = Depends(get_db)):
    start = time.perf_counter()
    result = predict_spam(email.text)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    text_hash = hashlib.sha256(email.text.encode("utf-8")).hexdigest()

    row = Prediction(
        text_hash=text_hash,
        label=result["label"],
        confidence=result["confidence"],
        latency_ms=latency_ms,
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return {
        **result,
        "id": row.id,
        "text_hash": row.text_hash,
        "latency_ms": row.latency_ms,
    }


@app.get("/history")
def history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(Prediction)
        .order_by(Prediction.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "text_hash": r.text_hash,
            "label": r.label,
            "confidence": r.confidence,
            "latency_ms": r.latency_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]