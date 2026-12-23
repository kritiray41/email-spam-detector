import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database import Base, get_db
from main import app

# Use an in-memory SQLite database for tests so MySQL isn't touched
SQLALCHEMY_TEST_URL = "sqlite:///:memory:"
test_engine = create_engine(
    SQLALCHEMY_TEST_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_spam():
    res = client.post(
        "/predict",
        json={"text": "URGENT! You have won a $1,000 Walmart gift card. Click here now!"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["label"] in {"SPAM", "HAM"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["text_hash"]) == 64
    assert data["id"] == 1
    assert data["latency_ms"] >= 0


def test_predict_empty_text_fails_validation():
    res = client.post("/predict", json={"text": "   "})
    assert res.status_code == 422


def test_history_returns_saved_predictions():
    client.post("/predict", json={"text": "Hey, are we still meeting at 3pm for coffee?"})
    client.post("/predict", json={"text": "Claim your free iPhone prize today!"})

    res = client.get("/history?limit=10")
    assert res.status_code == 200
    rows = res.json()
    assert len(rows) == 2
    assert all("text_hash" in r and "label" in r for r in rows)
