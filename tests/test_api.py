"""Valid and invalid input tests for the FastAPI /predict endpoint."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.api import app  # noqa: E402

client = TestClient(app)

VALID = {
    "requests_per_second": 900, "cpu_utilization": 70, "pending_requests": 300,
    "upstream_latency": 400, "retry_rate": 12, "active_instances": 10,
    "cache_hit_rate": 60, "promotion_active": 0,
}

VALID_STRESS = {
    "requests_per_second": 1800, "cpu_utilization": 95, "pending_requests": 1200,
    "upstream_latency": 800, "retry_rate": 30, "active_instances": 3,
    "cache_hit_rate": 15, "promotion_active": 1,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_valid_input_returns_label():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("SLA Breach Risk", "Service Stable")
    assert 0.0 <= body["breach_probability"] <= 1.0


def test_valid_stressed_input_predicted_breach():
    r = client.post("/predict", json=VALID_STRESS)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "SLA Breach Risk"


def test_invalid_negative_request_rate():
    payload = dict(VALID, requests_per_second=-10)
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert "negative" in r.text


def test_invalid_cpu_too_high():
    payload = dict(VALID, cpu_utilization=150)
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert "cpu_utilization" in r.text


def test_invalid_cpu_too_low():
    payload = dict(VALID, cpu_utilization=5)
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
