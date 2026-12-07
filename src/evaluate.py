"""Task 5 (evaluation part): locked-test evaluation of the frozen final model
and the LogisticRegression baseline. Reports V1, V2 and pooled test metrics.
"""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, confusion_matrix,
)

from src.config import (
    RAW_FEATURE_COLS, TARGET_COL, PROCESSED_DIR, MODELS_DIR, ARTIFACTS_DIR,
    FROZEN_PIPELINE_PATH, BASELINE_PIPELINE_PATH,
)


def metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], ["True 0", "True 1"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_evaluation() -> dict:
    final_pipe = joblib.load(FROZEN_PIPELINE_PATH)
    baseline_pipe = joblib.load(BASELINE_PIPELINE_PATH)

    tests = {
        "V1": pd.read_csv(PROCESSED_DIR / "v1_test.csv"),
        "V2": pd.read_csv(PROCESSED_DIR / "v2_test.csv"),
    }
    tests["Pooled"] = pd.concat([tests["V1"], tests["V2"]], ignore_index=True)

    out = {"final_model": {}, "baseline_lr": {}}
    for model_name, pipe in (("final_model", final_pipe),
                             ("baseline_lr", baseline_pipe)):
        for tname, df in tests.items():
            X = df[RAW_FEATURE_COLS]
            y = df[TARGET_COL].values
            pred = pipe.predict(X)
            m = metrics(y, pred)
            out[model_name][tname] = m
            cm = np.array(m["confusion_matrix"])
            plot_cm(cm, f"{model_name} - {tname} test",
                    ARTIFACTS_DIR / f"cm_{model_name}_{tname}.png")

    with open(ARTIFACTS_DIR / "test_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
