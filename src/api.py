"""Task 4: FastAPI model-serving.

Endpoints:
  GET  /health        -> {"status": "healthy", "model": "...", "version": "..."}
  POST /predict       -> {"prediction": "SLA Breach Risk" | "Service Stable",
                           "breach_probability": float}

Validation:
  - requests_per_second must be >= 0 (reject negative values)
  - cpu_utilization must be in [10, 100]
  - Other fields follow their physical ranges; all checked via Pydantic.
"""
import os
import sys
from pathlib import Path
import numpy as np
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

# Ensure src is importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FROZEN_PIPELINE_PATH, RAW_FEATURE_COLS  # noqa: E402

app = FastAPI(
    title="SLA Breach Predictor",
    description="Predicts whether the next 5-minute interval will breach the payment-gateway SLA.",
    version="1.0.0",
)

# Load frozen pipeline once at startup
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(FROZEN_PIPELINE_PATH)
    return _pipeline


# ---- Request schema ----

class PredictRequest(BaseModel):
    requests_per_second: float
    cpu_utilization: float
    pending_requests: float
    upstream_latency: float
    retry_rate: float
    active_instances: float
    cache_hit_rate: float
    promotion_active: int

    @field_validator("requests_per_second")
    @classmethod
    def rps_non_negative(cls, v):
        if v < 0:
            raise ValueError("requests_per_second must not be negative (got {})".format(v))
        return v

    @field_validator("cpu_utilization")
    @classmethod
    def cpu_range(cls, v):
        if not (10 <= v <= 100):
            raise ValueError("cpu_utilization must be between 10 and 100 (got {})".format(v))
        return v

    @field_validator("pending_requests")
    @classmethod
    def pending_range(cls, v):
        if v < 0:
            raise ValueError("pending_requests cannot be negative (got {})".format(v))
        return v

    @field_validator("upstream_latency")
    @classmethod
    def latency_range(cls, v):
        if v < 0:
            raise ValueError("upstream_latency cannot be negative (got {})".format(v))
        return v

    @field_validator("retry_rate")
    @classmethod
    def retry_range(cls, v):
        if not (0 <= v <= 100):
            raise ValueError("retry_rate must be between 0 and 100 (got {})".format(v))
        return v

    @field_validator("promotion_active")
    @classmethod
    def promo_binary(cls, v):
        if v not in (0, 1):
            raise ValueError("promotion_active must be 0 or 1 (got {})".format(v))
        return v


# ---- Endpoints ----

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "sla_breach_predictor",
        "version": "1.0.0",
        "pipeline_loaded": FROZEN_PIPELINE_PATH.exists(),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    row = pd.DataFrame([{col: getattr(req, col) for col in RAW_FEATURE_COLS}])
    pipe = get_pipeline()
    prediction = int(pipe.predict(row)[0])
    # Probability if the classifier supports it
    try:
        proba = float(pipe.predict_proba(row)[0][1])
    except AttributeError:
        proba = float(prediction)

    label = "SLA Breach Risk" if prediction == 1 else "Service Stable"
    return {
        "prediction": label,
        "prediction_code": prediction,
        "breach_probability": round(proba, 4),
    }
