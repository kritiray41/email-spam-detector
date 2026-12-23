from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from src.predict import predict_spam

app = FastAPI(title="Email Spam Detector API")


class Email(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(email: Email):
    return predict_spam(email.text)