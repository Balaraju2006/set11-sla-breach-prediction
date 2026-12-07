"""Tests for the batch predict CLI and the data generator."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import predict_csv  # noqa: E402
from src.config import PROCESSED_DIR  # noqa: E402


def test_predict_csv_produces_record_id_and_prediction(tmp_path):
    df = pd.read_csv(PROCESSED_DIR / "v1_test.csv").head(10)
    inp = tmp_path / "in.csv"
    outp = tmp_path / "out.csv"
    df.to_csv(inp, index=False)
    n = predict_csv(str(inp), str(outp))
    assert n == 10
    result = pd.read_csv(outp)
    assert list(result.columns) == ["record_id", "prediction"]
    assert set(result["prediction"].unique()) <= {0, 1}
