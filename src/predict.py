"""Batch prediction CLI.

Usage:
    python -m src.predict --input data/new_records.csv --output predictions.csv

Input CSV must contain the 8 raw feature columns (record_id optional).
Output CSV contains record_id and prediction (0 = stable, 1 = SLA breach risk).
"""
import argparse
import pandas as pd
import joblib

from src.config import RAW_FEATURE_COLS, FROZEN_PIPELINE_PATH


def predict_csv(input_path: str, output_path: str) -> int:
    df = pd.read_csv(input_path)
    missing = [c for c in RAW_FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    if "record_id" in df.columns:
        record_ids = df["record_id"].astype(str).tolist()
    else:
        record_ids = [f"REC-{i:04d}" for i in range(len(df))]

    pipe = joblib.load(FROZEN_PIPELINE_PATH)
    preds = pipe.predict(df[RAW_FEATURE_COLS])

    out = pd.DataFrame({"record_id": record_ids, "prediction": preds})
    out.to_csv(output_path, index=False)
    print(f"Wrote {len(out)} predictions to {output_path}")
    return len(out)


def main():
    ap = argparse.ArgumentParser(description="SLA breach batch prediction")
    ap.add_argument("--input", required=True, help="Path to input CSV")
    ap.add_argument("--output", required=True, help="Path to output CSV")
    args = ap.parse_args()
    predict_csv(args.input, args.output)


if __name__ == "__main__":
    main()
