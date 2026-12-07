# SET 11: Predicting Service-Level Breaches in a Digital Payment Gateway

End-to-end MLOps solution that predicts whether the coming five-minute interval
will experience a service-level (SLA) breach in a digital payment gateway.

## Repository layout

```
data/
  raw/                 dataset_v1.csv (800 records, seed 42), dataset_v2.csv (400 records, seed 43)
  processed/           60/20/20 train/validation/locked-test splits (seed 21)
  feature_store/       reusable feature pipeline + transformed feature files
models/                frozen final pipeline (final_pipeline.joblib) + LR baseline
artifacts/             evidence: metrics, confusion matrices, logs, API demo, Prefect evidence
src/
  config.py            central constants (ranges, weights, seeds, paths)
  data_generation.py   synthetic V1/V2 generation + splits
  features.py          derived features, feature/ColumnSelector transformers, feature store
  train.py             model training, tuning, MLflow tracking + registration, freezing
  evaluate.py          locked-test evaluation (V1, V2, pooled)
  predict.py           batch CLI: --input/--output CSV paths
  flow.py              Prefect orchestration of the full pipeline
  api.py               FastAPI /predict and /health
  client_demo.py       API client demo (2 valid, 2 invalid requests)
  demonstrate_reuse.py feature-reuse evidence
tests/                 valid/invalid input tests (pytest)
.github/workflows/     GitHub Actions CI (runs the test suite)
report/                report generation code and final PDF
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Full automated pipeline (Prefect: data -> features -> train -> evaluate -> smoke)
python -m src.flow

# 2. Batch prediction
python -m src.predict --input data/processed/v1_test.csv --output predictions.csv

# 3. Serve the frozen model
python -m uvicorn src.api:app --port 8000
python -m src.client_demo     # 2 valid + 2 invalid requests

# 4. Tests (valid + invalid inputs)
python -m pytest tests/ -v
```

## Results (locked test set)

| Model | V1 macro F1 | V2 macro F1 | Pooled macro F1 |
|---|---|---|---|
| Final (tuned Random Forest, registered `sla_breach_predictor`) | 0.731 | 0.751 | 0.754 |
| Logistic Regression baseline | 0.761 | 0.737 | 0.767 |

Bayes-optimal macro F1 for this generator (label noise N(0, 0.09) vs the risk
spread) is ~0.80, so both models operate close to the theoretical ceiling.

The final model is **frozen** in `models/final_pipeline.joblib`; the examiner can
run `src/predict.py` on independently generated unseen records.
