"""Task 1: Synthetic dataset generation (V1 and V2) and 60/20/20 splits (seed 21).

Generation recipe (SET 11):
- Sample independent normalized inputs a..h from U(0,1) (h is Bernoulli(0.5)).
- Map normalized draws to physical ranges; round integer counts; recompute the
  normalized values from the rounded physical values.
- risk = 0.16a + 0.14b + 0.13c + 0.14d + 0.10e + 0.11(1-f) + 0.09(1-g)
        + 0.05h + 0.17 * a * e      (recomputed normalized values)
- sla_breach = 1 if risk + N(0, 0.09^2) >= 0.55 else 0 (noise drawn independently).
- V2 flash-sale conditions: a, c, d, e drawn from U(0.25, 1) instead of U(0, 1).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    SEED_V1, SEED_V2, SPLIT_SEED, N_V1, N_V2, INPUT_RANGES,
    RAW_FEATURE_COLS, W, RISK_THRESHOLD, NOISE_SD, TARGET_COL,
    RAW_DIR, PROCESSED_DIR,
)

NORMALIZED_KEYS = {
    "requests_per_second": "a",
    "cpu_utilization": "b",
    "pending_requests": "c",
    "upstream_latency": "d",
    "retry_rate": "e",
    "active_instances": "f",
    "cache_hit_rate": "g",
    "promotion_active": "h",
}


def _risk_from_normalized(nu: dict) -> float:
    return (
        W["a"] * nu["a"] + W["b"] * nu["b"] + W["c"] * nu["c"]
        + W["d"] * nu["d"] + W["e"] * nu["e"]
        + W["f_inverse"] * (1.0 - nu["f"]) + W["g_inverse"] * (1.0 - nu["g"])
        + W["h"] * nu["h"] + W["ae"] * nu["a"] * nu["e"]
    )


def generate_version(n_records: int, seed: int, version: str,
                     truncated_cols=None) -> pd.DataFrame:
    """Generate one dataset version. truncated_cols: inputs drawn U(0.25,1) (V2)."""
    rng = np.random.default_rng(seed)
    truncated_cols = truncated_cols or []
    rows = []
    for _ in range(n_records):
        nu = {}
        for col in RAW_FEATURE_COLS:
            if col == "promotion_active":
                nu[NORMALIZED_KEYS[col]] = float(rng.random() < 0.5)  # Bernoulli(0.5)
            elif col in truncated_cols:
                nu[NORMALIZED_KEYS[col]] = rng.uniform(0.25, 1.0)
            else:
                nu[NORMALIZED_KEYS[col]] = rng.uniform(0.0, 1.0)

        # Map to physical ranges, round integer counts, recompute normalized values
        phys = {}
        for col in RAW_FEATURE_COLS:
            lo, hi, is_int = INPUT_RANGES[col]
            key = NORMALIZED_KEYS[col]
            val = lo + nu[key] * (hi - lo)
            if is_int:
                val = int(round(val))
                nu[key] = (val - lo) / (hi - lo)  # recompute normalized
                val = int(val)
            phys[col] = val

        risk = _risk_from_normalized(nu)
        noise = rng.normal(0.0, NOISE_SD)
        breach = int(risk + noise >= RISK_THRESHOLD)
        rows.append({
            **phys,
            "risk_score": round(risk, 6),
            TARGET_COL: breach,
        })
    df = pd.DataFrame(rows)
    df.insert(0, "record_id", [f"{version}-{i:04d}" for i in range(len(df))])
    return df


def split_version(df: pd.DataFrame) -> dict:
    """60% train / 20% validation / 20% locked test, seed 21, stratified."""
    train_val, test = train_test_split(
        df, test_size=0.20, random_state=SPLIT_SEED, stratify=df[TARGET_COL])
    train, val = train_test_split(
        train_val, test_size=0.25, random_state=SPLIT_SEED,
        stratify=train_val[TARGET_COL])
    return {"train": train, "val": val, "test": test}


def run_generation() -> dict:
    v1 = generate_version(N_V1, SEED_V1, "V1")
    v2 = generate_version(N_V2, SEED_V2, "V2", truncated_cols=[
        "requests_per_second",  # a: U(0.25, 1)
        "pending_requests",     # c: U(0.25, 1)
        "upstream_latency",     # d: U(0.25, 1)
        "retry_rate",           # e: U(0.25, 1)
    ])
    v1.to_csv(RAW_DIR / "dataset_v1.csv", index=False)
    v2.to_csv(RAW_DIR / "dataset_v2.csv", index=False)

    splits = {}
    for ver, df in (("v1", v1), ("v2", v2)):
        parts = split_version(df)
        for part, pdf in parts.items():
            path = PROCESSED_DIR / f"{ver}_{part}.csv"
            pdf.to_csv(path, index=False)
        splits[ver] = parts

    summary = {
        "v1_records": len(v1), "v2_records": len(v2),
        "v1_breach_rate": float(v1[TARGET_COL].mean()),
        "v2_breach_rate": float(v2[TARGET_COL].mean()),
        "splits": {
            f"{ver}_{part}": int(len(pdf))
            for ver, parts in splits.items() for part, pdf in parts.items()
        },
    }
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps(run_generation(), indent=2))
