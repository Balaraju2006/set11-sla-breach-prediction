"""Task 2 evidence: demonstrate feature reuse and identical train/inference transforms.

The feature pipeline saved in the feature store (fitted on V1 training data only)
is applied here to brand-new raw records at 'inference time' and compared against
the training-time transformation of the same records. The values must be identical.
"""
import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from src.config import (
    RAW_FEATURE_COLS, FEATURE_STORE_DIR, PROCESSED_DIR, ARTIFACTS_DIR,
)
from src.features import apply_pipeline_to_raw, build_preprocessing_pipeline


def main():
    lines = []
    pipeline_path = FEATURE_STORE_DIR / "feature_pipeline_v1.joblib"
    pipeline = joblib.load(pipeline_path)

    # 1) Training-time features from the feature store (created during training)
    train_df = pd.read_csv(PROCESSED_DIR / "v1_train.csv")
    stored = pd.read_csv(FEATURE_STORE_DIR / "X_v1_train.csv")
    stored_feats = stored.drop(columns=["record_id", "sla_breach"]).values

    # 2) Inference-time transformation of the SAME raw records via the reused pipeline
    raw = train_df[RAW_FEATURE_COLS]
    recomputed = pipeline.transform(raw)

    identical_train = bool(np.allclose(stored_feats, recomputed, atol=1e-9))
    lines.append(
        f"Training-time feature matrix : {stored_feats.shape}\n"
        f"Inference-time recompute    : {recomputed.shape}\n"
        f"Identical (atol=1e-9)       : {identical_train}")

    # 3) Apply to genuinely new records (from the locked test set, never used in training)
    test_df = pd.read_csv(PROCESSED_DIR / "v2_test.csv").head(5)
    new_X = apply_pipeline_to_raw(test_df)
    lines.append(f"\nNew (V2 test) records transformed through the SAME pipeline: "
                 f"{new_X.shape}")

    # 4) Refitting a fresh pipeline on the same training data reproduces the same
    #    transformation parameters (deterministic, reusable artifact)
    fresh = build_preprocessing_pipeline(RAW_FEATURE_COLS)
    fresh.fit(raw)
    same_mean = np.allclose(
        fresh.named_steps["scaler"].mean_,
        pipeline.named_steps["scaler"].mean_)
    lines.append(f"Fresh refit reproduces scaler statistics: {same_mean}")

    lines.append("\nConclusion: the feature file/transformer is reused verbatim for "
                 "training and inference; transformations are identical.")
    text = "\n".join(lines)
    print(text)
    out = ARTIFACTS_DIR / "feature_reuse.txt"
    out.write_text(text)
    assert identical_train, "Feature reuse demonstration FAILED"
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
