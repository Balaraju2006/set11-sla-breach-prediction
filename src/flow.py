"""Task 4: Prefect workflow automation.

Orchestrates: generate -> feature store -> train (MLflow) -> evaluate -> predict smoke.
Run with:  python -m src.flow
"""
import json
import os
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

from datetime import datetime, timezone

from prefect import flow, task, get_run_logger

from src.config import ARTIFACTS_DIR, PROCESSED_DIR
from src.data_generation import run_generation
from src.features import prepare_feature_store
from src.train import run_training
from src.evaluate import run_evaluation


@task(name="generate-datasets", retries=1, retry_delay_seconds=5)
def task_generate():
    return run_generation()


@task(name="build-feature-store", retries=1, retry_delay_seconds=5)
def task_features():
    return prepare_feature_store(overwrite=True)


@task(name="train-and-track")
def task_train():
    return run_training()


@task(name="evaluate-locked-test")
def task_evaluate():
    return run_evaluation()


@task(name="predict-smoke-test")
def task_predict_smoke():
    import pandas as pd
    from src.predict import predict_csv
    df = pd.read_csv(PROCESSED_DIR / "v1_test.csv").head(5)
    inp = ARTIFACTS_DIR / "smoke_input.csv"
    outp = ARTIFACTS_DIR / "smoke_predictions.csv"
    df.to_csv(inp, index=False)
    predict_csv(str(inp), str(outp))
    preds = pd.read_csv(outp)
    assert set(preds.columns) >= {"record_id", "prediction"}
    return {"n": len(preds), "output": str(outp)}


@flow(name="sla-breach-mlops-pipeline", log_prints=True)
def mlops_pipeline():
    gen = task_generate()
    fs = task_features()
    tr = task_train()
    ev = task_evaluate()
    sm = task_predict_smoke()

    evidence = {
        "flow": "sla-breach-mlops-pipeline",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "generation": gen,
        "feature_store": fs,
        "selected_model": tr["selected_model"],
        "selected_val_macro_f1": tr["selected_val_macro_f1"],
        "test_final_v1_macro_f1": ev["final_model"]["V1"]["macro_f1"],
        "test_final_v2_macro_f1": ev["final_model"]["V2"]["macro_f1"],
        "test_final_pooled_macro_f1": ev["final_model"]["Pooled"]["macro_f1"],
        "smoke_test": sm,
        "tasks": [
            "generate-datasets", "build-feature-store", "train-and-track",
            "evaluate-locked-test", "predict-smoke-test",
        ],
    }
    with open(ARTIFACTS_DIR / "prefect_evidence.json", "w") as f:
        json.dump(evidence, f, indent=2)
    return evidence


if __name__ == "__main__":
    result = mlops_pipeline()
    print(json.dumps(result, indent=2))
