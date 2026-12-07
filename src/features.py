"""Task 2: Feature engineering and feature store.

Derived features (all from raw columns only; no target, no noise, no full equation):
  load_per_instance     = requests_per_second / active_instances
  queue_per_instance    = pending_requests / active_instances
  retry_intensity       = requests_per_second * retry_rate / 100
  effective_latency     = upstream_latency * (1 + retry_rate / 100)

Preprocessing pipeline:
  - Imputation (median), applied only to raw+derived columns.
  - Standard scaling.
  - Pipeline is FIT only on TRAINING data, then applied identically at inference.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    RAW_FEATURE_COLS, DERIVED_FEATURE_COLS, TARGET_COL, FEATURE_STORE_DIR, PROCESSED_DIR,
)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Picklable column selector used inside model pipelines."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return df[list(self.columns)].values


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer: adds derived features, drops 'risk_score' and 'record_id'."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy() if not isinstance(X, pd.DataFrame) else X.copy()
        eps = 1e-6
        df["load_per_instance"] = (
            df["requests_per_second"] / (df["active_instances"] + eps)
        )
        df["queue_per_instance"] = (
            df["pending_requests"] / (df["active_instances"] + eps)
        )
        df["retry_intensity"] = df["requests_per_second"] * df["retry_rate"] / 100.0
        df["effective_latency"] = df["upstream_latency"] * (1.0 + df["retry_rate"] / 100.0)
        # Drop columns that must NOT be used as model inputs
        drop_cols = ["risk_score", "record_id", TARGET_COL]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        return df


def build_preprocessing_pipeline(feature_cols: list) -> Pipeline:
    return Pipeline([
        ("engineer", FeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def prepare_feature_store(overwrite: bool = False) -> dict:
    """
    Fits the pipeline on V1 training data and saves:
      - feature_store/feature_pipeline_v1.joblib
      - feature_store/X_{v1,v2}_{train,val,test}.csv (processed)
    Returns paths dict.
    """
    feature_pipeline_path = FEATURE_STORE_DIR / "feature_pipeline_v1.joblib"
    if feature_pipeline_path.exists() and not overwrite:
        pipeline = joblib.load(feature_pipeline_path)
    else:
        train_df = pd.read_csv(PROCESSED_DIR / "v1_train.csv")
        X_train = train_df[RAW_FEATURE_COLS]
        pipeline = build_preprocessing_pipeline(RAW_FEATURE_COLS + DERIVED_FEATURE_COLS)
        pipeline.fit(X_train)
        joblib.dump(pipeline, feature_pipeline_path)

    paths = {}
    for ver in ("v1", "v2"):
        for split in ("train", "val", "test"):
            df = pd.read_csv(PROCESSED_DIR / f"{ver}_{split}.csv")
            X_raw = df[RAW_FEATURE_COLS]
            X_proc = pipeline.transform(X_raw)
            # Retrieve feature names from the pipeline
            feature_names = _get_feature_names(pipeline, X_raw)
            X_df = pd.DataFrame(X_proc, columns=feature_names, index=df.index)
            X_df.insert(0, "record_id", df["record_id"].values)
            X_df[TARGET_COL] = df[TARGET_COL].values
            out_path = FEATURE_STORE_DIR / f"X_{ver}_{split}.csv"
            X_df.to_csv(out_path, index=False)
            paths[f"{ver}_{split}"] = str(out_path)
    return {"pipeline": str(feature_pipeline_path), **paths}


def _get_feature_names(pipeline: Pipeline, X_sample: pd.DataFrame) -> list:
    """Get feature names after the full pipeline runs."""
    intermediate = pipeline.named_steps["engineer"].transform(X_sample)
    if isinstance(intermediate, pd.DataFrame):
        return list(intermediate.columns)
    n = intermediate.shape[1]
    return [f"feature_{i}" for i in range(n)]


def load_feature_data(ver: str, split: str):
    """Return (X_array, y_array, record_ids) from the feature store."""
    df = pd.read_csv(FEATURE_STORE_DIR / f"X_{ver}_{split}.csv")
    record_ids = df["record_id"].values
    y = df[TARGET_COL].values
    feature_cols = [c for c in df.columns if c not in ("record_id", TARGET_COL)]
    return df[feature_cols].values, y, record_ids


def apply_pipeline_to_raw(raw_df: pd.DataFrame) -> np.ndarray:
    """Apply the saved pipeline to arbitrary raw input at inference time."""
    pipeline = joblib.load(FEATURE_STORE_DIR / "feature_pipeline_v1.joblib")
    X_raw = raw_df[RAW_FEATURE_COLS]
    return pipeline.transform(X_raw)


if __name__ == "__main__":
    import json
    paths = prepare_feature_store(overwrite=True)
    print(json.dumps(paths, indent=2))
