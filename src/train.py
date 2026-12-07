"""Task 3: Model development, hyperparameter tuning, MLflow tracking, and registration.

- Compares feature combinations C1 (raw), C2 (raw+derived), C3 (selected) with LR.
- Trains LogisticRegression (baseline), RandomForest, HistGradientBoosting.
- Tunes RandomForest with RandomizedSearchCV (3-fold CV on training split only).
- All runs logged to local MLflow (file store) with data version tags and params.
- Best model selected on VALIDATION macro-F1 only, registered, and frozen with joblib.
- Final model refit on train+validation before freezing (test stays locked).
"""
import json
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_SEED, RAW_FEATURE_COLS, TARGET_COL, PROCESSED_DIR, MODELS_DIR,
    ARTIFACTS_DIR, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME,
    FROZEN_PIPELINE_PATH, BASELINE_PIPELINE_PATH, FEATURE_COMBOS,
)
from src.features import build_preprocessing_pipeline, FeatureEngineer, ColumnSelector
from scipy.stats import randint, uniform

RANDOM_STATE = MODEL_SEED


def load_split(ver: str, part: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{ver}_{part}.csv")


def combined(part: str) -> pd.DataFrame:
    return pd.concat([load_split("v1", part), load_split("v2", part)],
                     ignore_index=True)


def make_model_pipeline(clf, feature_cols):
    """Pipeline: feature engineering -> select columns -> classifier."""
    from src.features import ColumnSelector
    return Pipeline([
        ("engineer", FeatureEngineer()),
        ("select", ColumnSelector(feature_cols)),
        ("clf", clf),
    ])


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def get_candidates():
    return {
        "logistic_regression": LogisticRegression(
            max_iter=5000, C=1.0, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE),
    }


def run_training() -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("sla_breach_set11")

    train_df = combined("train")
    val_df = combined("val")
    X_train_raw = train_df[RAW_FEATURE_COLS]
    y_train = train_df[TARGET_COL].values
    X_val_raw = val_df[RAW_FEATURE_COLS]
    y_val = val_df[TARGET_COL].values

    # ---------- Step A: feature-combination comparison with LR ----------
    combo_results = {}
    for combo_name, cols in FEATURE_COMBOS.items():
        pipe = make_model_pipeline(LogisticRegression(max_iter=5000,
                                                      random_state=RANDOM_STATE), cols)
        pipe.fit(X_train_raw, y_train)
        preds = pipe.predict(X_val_raw)
        combo_results[combo_name] = eval_metrics(y_val, preds)

    best_combo = max(combo_results, key=lambda k: combo_results[k]["macro_f1"])
    best_cols = FEATURE_COMBOS[best_combo]

    # ---------- Step B: candidate models on best combo ----------
    results = []
    fitted = {}
    for name, clf in get_candidates().items():
        pipe = make_model_pipeline(clf, best_cols)
        pipe.fit(X_train_raw, y_train)
        preds = pipe.predict(X_val_raw)
        m = eval_metrics(y_val, preds)
        with mlflow.start_run(run_name=f"{name}_{best_combo}"):
            mlflow.set_tag("model", name)
            mlflow.set_tag("data_version", "V1+V2")
            mlflow.set_tag("feature_combo", best_combo)
            mlflow.set_tags({"stage": "candidate"})
            mlflow.log_param("model", name)
            mlflow.log_param("feature_combo", best_combo)
            mlflow.log_param("n_features", len(best_cols))
            mlflow.log_param("train_size", len(X_train_raw))
            mlflow.log_param("val_size", len(X_val_raw))
            for k, v in m.items():
                mlflow.log_metric(f"val_{k}", v)
        results.append({"model": name, "tuned": False, **m})
        fitted[name] = pipe

    # ---------- Step C: tune RandomForest, LogisticRegression, HGB, Stacking ----------
    param_dist_rf = {
        "clf__n_estimators": randint(200, 600),
        "clf__max_depth": [None, 6, 10, 14, 20],
        "clf__min_samples_split": randint(2, 12),
        "clf__min_samples_leaf": randint(1, 6),
        "clf__max_features": ["sqrt", "log2", None],
    }
    param_dist_hgb = {
        "clf__max_iter": randint(100, 400),
        "clf__learning_rate": uniform(0.03, 0.25),
        "clf__max_leaf_nodes": randint(15, 50),
        "clf__min_samples_leaf": randint(10, 40),
        "clf__l2_regularization": uniform(0.0, 1.0),
    }
    param_dist_lr = {
        "clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    tuning_specs = [
        ("random_forest_tuned", RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1), param_dist_rf, 25),
        ("hist_gradient_boosting_tuned", HistGradientBoostingClassifier(
            random_state=RANDOM_STATE), param_dist_hgb, 25),
        ("logistic_regression_tuned", LogisticRegression(
            max_iter=5000, random_state=RANDOM_STATE), param_dist_lr, None),
    ]
    for tuned_name, base_clf, dist, n_iter in tuning_specs:
        if n_iter is None:
            from sklearn.model_selection import GridSearchCV
            search_obj = GridSearchCV(
                make_model_pipeline(base_clf, best_cols),
                param_grid=dist, cv=cv, scoring="f1_macro", n_jobs=-1)
        else:
            search_obj = RandomizedSearchCV(
                make_model_pipeline(base_clf, best_cols),
                param_distributions=dist, n_iter=n_iter, cv=cv,
                scoring="f1_macro", random_state=RANDOM_STATE, n_jobs=-1)
        search_obj.fit(X_train_raw, y_train)
        best_p = {
            k.replace("clf__", ""): (int(v) if isinstance(v, np.integer) else
                                      (float(v) if isinstance(v, np.floating) else
                                       (None if v is None else v)))
            for k, v in search_obj.best_params_.items()}
        tuned_pipe = search_obj.best_estimator_
        preds = tuned_pipe.predict(X_val_raw)
        m_tuned = eval_metrics(y_val, preds)
        with mlflow.start_run(run_name=tuned_name):
            mlflow.set_tag("model", tuned_name)
            mlflow.set_tag("data_version", "V1+V2")
            mlflow.set_tags({"stage": "tuning"})
            mlflow.log_param("model", tuned_name)
            mlflow.log_param("feature_combo", best_combo)
            mlflow.log_param("search", "CV(5-fold, f1_macro)")
            for k, v in best_p.items():
                mlflow.log_param(f"best_{k}", str(v))
            for k, v in m_tuned.items():
                mlflow.log_metric(f"val_{k}", v)
            mlflow.log_metric("cv_best_f1_macro", float(search_obj.best_score_))
        results.append({"model": tuned_name, "tuned": True, **m_tuned})
        fitted[tuned_name] = tuned_pipe

    # --- Stacking ensemble: base estimators are the tuned models; meta = LR ---

    best_rf_pipe = fitted["random_forest_tuned"]
    best_hgb_pipe = fitted["hist_gradient_boosting_tuned"]
    best_lr_pipe = fitted["logistic_regression_tuned"]

    stacking_base = [
        ("rf", best_rf_pipe.named_steps["clf"]),
        ("hgb", best_hgb_pipe.named_steps["clf"]),
        ("lr", best_lr_pipe.named_steps["clf"]),
    ]
    stack_meta = LogisticRegression(max_iter=5000, C=1.0, random_state=RANDOM_STATE)

    # Apply the FeatureEngineer once, then use the stacking CLF
    eng = FeatureEngineer()
    sel = ColumnSelector(best_cols)

    X_train_eng = sel.transform(eng.transform(X_train_raw))
    X_val_eng = sel.transform(eng.transform(X_val_raw))
    stack_clf = StackingClassifier(
        estimators=stacking_base, final_estimator=stack_meta,
        cv=5, passthrough=False, n_jobs=-1)
    stack_clf.fit(X_train_eng, y_train)
    preds_s = stack_clf.predict(X_val_eng)
    m_stack = eval_metrics(y_val, preds_s)

    # Wrap into a full pipeline for serialisation
    stack_pipe = Pipeline([
        ("engineer", FeatureEngineer()),
        ("select", ColumnSelector(best_cols)),
        ("clf", stack_clf),
    ])

    with mlflow.start_run(run_name="stacking_ensemble"):
        mlflow.set_tag("model", "stacking_ensemble")
        mlflow.set_tag("data_version", "V1+V2")
        mlflow.set_tags({"stage": "tuning"})
        mlflow.log_param("model", "stacking_ensemble")
        mlflow.log_param("estimators", "rf+hgb+lr")
        mlflow.log_param("meta", "logistic_regression")
        mlflow.log_param("cv", "5")
        for k, v in m_stack.items():
            mlflow.log_metric(f"val_{k}", v)
    results.append({"model": "stacking_ensemble", "tuned": True, **m_stack})
    fitted["stacking_ensemble"] = stack_pipe

    # ---------- Step D: select best on validation macro-F1 ----------
    best_row = max(results, key=lambda r: r["macro_f1"])
    best_name = best_row["model"]
    best_pipe = fitted[best_name]

    # Refit on train+val, freeze, and log to MLflow registry
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    final_pipe = make_model_pipeline(
        best_pipe.named_steps["clf"], best_cols)
    final_pipe.fit(trainval_df[RAW_FEATURE_COLS], trainval_df[TARGET_COL].values)

    joblib.dump(final_pipe, FROZEN_PIPELINE_PATH)

    # Baseline frozen for comparison
    baseline_pipe = make_model_pipeline(
        LogisticRegression(max_iter=5000, random_state=RANDOM_STATE), best_cols)
    baseline_pipe.fit(trainval_df[RAW_FEATURE_COLS], trainval_df[TARGET_COL].values)
    joblib.dump(baseline_pipe, BASELINE_PIPELINE_PATH)

    with mlflow.start_run(run_name="FINAL_selected_model") as run:
        mlflow.set_tag("model", best_name)
        mlflow.set_tag("data_version", "V1+V2")
        mlflow.set_tags({"stage": "final"})
        mlflow.log_param("selected_model", best_name)
        mlflow.log_param("feature_combo", best_combo)
        for k, v in best_row.items():
            if k != "model":
                mlflow.log_metric(f"val_{k}", v)
        mlflow.log_param("frozen_path", str(FROZEN_PIPELINE_PATH))
        mlflow.sklearn.log_model(
            final_pipe, name="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=[
                "src.features.ColumnSelector",
                "src.features.FeatureEngineer",
                "sklearn.pipeline.Pipeline",
            ],
        )
        final_run_id = run.info.run_id

    summary = {
        "feature_combo_comparison": combo_results,
        "best_combo": best_combo,
        "model_comparison": results,
        "selected_model": best_name,
        "selected_val_macro_f1": best_row["macro_f1"],
        "tuned_model_best_params": {
            r["model"]: {p: str(v) for p, v in
                         fitted[r["model"]].named_steps["clf"].get_params(deep=False).items()
                         if not hasattr(v, "fit") and v is not None}
            for r in results if r["tuned"]
        },
        "final_mlflow_run_id": final_run_id,
        "frozen_pipeline": str(FROZEN_PIPELINE_PATH),
        "registered_model": REGISTERED_MODEL_NAME,
    }

    # Export MLflow evidence (all runs of the experiment)
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    exp = client.get_experiment_by_name("sla_breach_set11")
    runs_evidence = []
    if exp is not None:
        for r in client.search_runs([exp.experiment_id],
                                     order_by=["metrics.val_macro_f1 DESC"]):
            runs_evidence.append({
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "params": dict(r.data.params),
                "metrics": {k: round(v, 4) for k, v in r.data.metrics.items()},
                "tags": {k: v for k, v in r.data.tags.items()
                         if not k.startswith("mlflow.")},
            })
    summary["mlflow_runs"] = runs_evidence

    with open(ARTIFACTS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
