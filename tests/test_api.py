import os
import sys
import json
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.main import app

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "sentiment": -0.8627,
    "sentiment_pos": 0.102,
    "sentiment_neu": 0.746,
    "sentiment_neg": 0.152,
    "Open": 3953.22,
    "High": 4028.57,
    "Low": 3929.37,
    "Close": 4018.88,
    "Volume": 21200.0,
    "SMA_5": 4099.686,
    "SMA_10": 4078.185,
    "EMA_5": 4073.475339062618,
    "EMA_10": 4095.930244672378,
    "MACD": -38.27433751089848,
    "RSI": 28.270803060277657,
    "OBV": -84180800.0
}


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_predict_missing_fields():
    response = client.post("/api/v1/predict", json={})
    assert response.status_code == 422 or response.status_code == 405
    if response.status_code == 422:
        data = response.json()
        assert "detail" in data


def test_predict_invalid_types():
    payload = SAMPLE_PAYLOAD.copy()
    payload["Open"] = "not_a_number"
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_close():
    payload = SAMPLE_PAYLOAD.copy()
    payload["Close"] = -100.0
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code in (200, 422)


def test_openapi_docs():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    data = response.json()
    assert "paths" in data
    assert "/predict" in str(data["paths"]) or "/api/v1/predict" in str(data["paths"])


def test_prediction_input_schema():
    from app.schemas import PredictionInput
    validated = PredictionInput(**SAMPLE_PAYLOAD)
    assert validated.sentiment == SAMPLE_PAYLOAD["sentiment"]
    assert validated.Close == SAMPLE_PAYLOAD["Close"]
    assert validated.RSI == SAMPLE_PAYLOAD["RSI"]
