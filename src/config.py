"""Central configuration for the SLA breach prediction project (SET 11)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_STORE_DIR = DATA_DIR / "feature_store"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MLRUNS_DIR = BASE_DIR / "mlruns"
REPORT_DIR = BASE_DIR / "report"

for _d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, FEATURE_STORE_DIR, MODELS_DIR, ARTIFACTS_DIR, MLRUNS_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Seeds
SEED_V1 = 42
SEED_V2 = 43
SPLIT_SEED = 21
MODEL_SEED = 21

# Dataset sizes
N_V1 = 800
N_V2 = 400

# Physical ranges: column -> (low, high, is_integer)
INPUT_RANGES = {
    "requests_per_second": (50, 2000, True),
    "cpu_utilization": (10, 100, False),
    "pending_requests": (0, 1500, True),
    "upstream_latency": (50, 900, False),
    "retry_rate": (0, 35, False),
    "active_instances": (2, 20, True),
    "cache_hit_rate": (10, 95, False),
    "promotion_active": (0, 1, True),  # Bernoulli(0.5)
}

RAW_FEATURE_COLS = list(INPUT_RANGES.keys())

DERIVED_FEATURE_COLS = [
    "load_per_instance",
    "queue_per_instance",
    "retry_intensity",
    "effective_latency",
]

# Risk-score weights on normalized inputs
W = {
    "a": 0.16, "b": 0.14, "c": 0.13, "d": 0.14, "e": 0.10,
    "f_inverse": 0.11, "g_inverse": 0.09, "h": 0.05, "ae": 0.17,
}
RISK_THRESHOLD = 0.55
NOISE_SD = 0.09

TARGET_COL = "sla_breach"

# Feature combinations compared on validation
FEATURE_COMBOS = {
    "C1_raw": RAW_FEATURE_COLS,
    "C2_raw_plus_derived": RAW_FEATURE_COLS + DERIVED_FEATURE_COLS,
    "C3_selected": [
        "requests_per_second", "cpu_utilization", "pending_requests",
        "upstream_latency", "retry_rate", "active_instances",
        "cache_hit_rate", "promotion_active",
        "load_per_instance", "retry_intensity",
    ],
}

MLFLOW_DB_PATH = BASE_DIR / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"
REGISTERED_MODEL_NAME = "sla_breach_predictor"
FROZEN_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
BASELINE_PIPELINE_PATH = MODELS_DIR / "baseline_lr.joblib"
