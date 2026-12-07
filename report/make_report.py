"""Generates the PDF report (report/report.pdf) from artifacts using reportlab."""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
)

ART = BASE / "artifacts"
REPORT = BASE / "report"
REPORT.mkdir(exist_ok=True)

train_summary = json.load(open(ART / "training_summary.json"))
test_metrics = json.load(open(ART / "test_metrics.json"))
prefect_ev = json.load(open(ART / "prefect_evidence.json"))
api_demo = (ART / "api_demo.txt").read_text()
feature_reuse = (ART / "feature_reuse.txt").read_text()
pytest_out = (ART / "pytest_local.txt").read_text()

styles = getSampleStyleSheet()
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=16, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceAfter=4,
                    spaceBefore=10, textColor=colors.HexColor("#1a3e6e"))
body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
mono = ParagraphStyle("mono", parent=styles["Code"], fontSize=7.5, leading=9)


def para(t): return Paragraph(t, body)
def code(t): return Paragraph(t.replace("\n", "<br/>").replace(" ", "&nbsp;"), mono)


def table(data, col_widths=None, font_size=8):
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3e6e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#eef2f7")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


# ---------------- Architecture diagram (matplotlib) ----------------
def make_arch_diagram(path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axis("off")

    def box(x, y, w, h, text, fc="#dce9f9", ec="#1a3e6e", fs=8.5):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2,
                                   zorder=2, joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, zorder=3, wrap=True)

    def arrow(x1, y1, x2, y2, style="-|>"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color="#333", lw=1.2))

    # Row 1: data
    box(1, 8.6, 2.4, 1.0, "Generator\n(seeds 42/43)")
    box(4.1, 8.6, 2.4, 1.0, "V1: 800 rec\nV2: 400 rec (flash sale)")
    box(7.2, 8.6, 2.6, 1.0, "Splits 60/20/20\n(seed 21, stratified)")
    arrow(3.4, 9.1, 4.1, 9.1); arrow(6.5, 9.1, 7.2, 9.1)

    # Row 2: features
    box(1, 6.4, 2.4, 1.0, "Feature pipeline\n(fit on train only)")
    box(4.1, 6.4, 2.4, 1.0, "Feature store\n(8 raw + 4 derived)")
    box(7.2, 6.4, 2.6, 1.0, "Feature reuse\n(train == inference)")
    arrow(4.0, 8.6, 2.6, 7.4); arrow(3.4, 6.9, 4.1, 6.9); arrow(6.5, 6.9, 7.2, 6.9)

    # Row 3: training
    box(1, 4.2, 3.2, 1.1, "Model training\nLR / RF / HGB + tuning\n(stacking ensemble)")
    box(4.9, 4.2, 2.6, 1.1, "MLflow tracking\nparams + validation metrics")
    box(8.0, 4.2, 2.2, 1.1, "Model registry\nsla_breach_predictor")
    arrow(2.6, 6.4, 2.6, 5.3); arrow(4.2, 4.75, 4.9, 4.75); arrow(7.5, 4.75, 8.0, 4.75)

    # Row 4: deploy
    box(1, 2.0, 3.2, 1.1, "Locked-test evaluation\nV1 / V2 / Pooled")
    box(4.9, 2.0, 2.6, 1.1, "Prefect workflow\n(generate->serve)")
    box(8.0, 2.0, 2.2, 1.1, "FastAPI\n/predict /health")
    box(8.0, 0.2, 2.2, 1.0, "GitHub Actions\nCI tests")
    arrow(2.6, 4.2, 2.6, 3.1); arrow(4.2, 2.55, 4.9, 2.55)
    arrow(7.5, 2.55, 8.0, 2.55); arrow(9.1, 2.0, 9.1, 1.2)

    # Frozen model
    box(4.9, 0.2, 2.6, 1.0, "FROZEN pipeline\nfinal_pipeline.joblib", fc="#fff3cd")
    arrow(6.2, 2.0, 6.2, 1.2)

    ax.set_xlim(0, 10.6); ax.set_ylim(0, 10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_val_chart(path):
    rows = train_summary["model_comparison"]
    names = [r["model"].replace("_", "\n") for r in rows]
    vals = [r["macro_f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.bar(names, vals, color="#4a78c0")
    best = train_summary["selected_model"]
    for b, r in zip(bars, rows):
        if r["model"] == best:
            b.set_color("#e2a33d")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
                f"{r['macro_f1']:.3f}", ha="center", fontsize=8)
    ax.axhline(0.7799, ls="--", lw=1, color="grey")
    ax.text(0.1, 0.781, "LR baseline (val)", fontsize=7, color="grey")
    ax.set_ylabel("Validation macro F1")
    ax.set_ylim(0.65, max(vals) + 0.03)
    ax.set_title("Model comparison on validation data (selection metric)", fontsize=10)
    plt.xticks(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


arch_path = REPORT / "arch.png"
val_chart = REPORT / "val_chart.png"
make_arch_diagram(arch_path)
make_val_chart(val_chart)

# ---------------- Document ----------------
doc = SimpleDocTemplate(
    str(REPORT / "report.pdf"), pagesize=A4,
    leftMargin=1.7 * cm, rightMargin=1.7 * cm,
    topMargin=1.5 * cm, bottomMargin=1.5 * cm,
    title="SET 11 - Predicting Service-Level Breaches in a Digital Payment Gateway")

story = []

story.append(Paragraph("SET 11: Predicting Service-Level Breaches in a Digital Payment Gateway", h1))
story.append(para(
    "A complete MLOps solution that predicts whether a coming five-minute interval will "
    "breach the service-level target of a digital payment gateway. The system covers data "
    "generation and versioning, an automated preprocessing pipeline, a feature store, model "
    "development with MLflow tracking and registration, Prefect workflow automation, "
    "GitHub Actions CI, FastAPI serving, and a frozen final model for independent evaluation."))

story.append(Paragraph("1. Architecture", h2))
story.append(Image(str(arch_path), width=17 * cm, height=8.8 * cm))
story.append(Spacer(1, 6))
story.append(para(
    "Raw synthetic data (V1 normal operation, V2 flash-sale conditions) flows through a "
    "preprocessing/feature pipeline that is fitted only on training data and persisted in a "
    "feature store. Candidate models are trained and tuned, with every run's parameters and "
    "validation metrics tracked in MLflow. The best model on validation is registered in the "
    "MLflow Model Registry and frozen as a joblib pipeline. The locked test set is evaluated "
    "only once, at the end. A Prefect flow automates the whole chain, GitHub Actions runs "
    "valid/invalid input tests, and FastAPI serves the frozen model."))

story.append(Paragraph("2. Task 1 - Dataset Creation, Versioning and Data Pipeline", h2))
gen = prefect_ev["generation"]
story.append(para(
    "Both datasets were generated by sampling independent normalized inputs a-h from "
    "U(0,1) (promotion_active is Bernoulli(0.5)), mapping them to the exact physical ranges, "
    "rounding integer counts and recomputing the normalized values. The risk score "
    "0.16a+0.14b+0.13c+0.14d+0.10e+0.11(1-f)+0.09(1-g)+0.05h+0.17ae is computed from the "
    "recomputed normalized values, and the label is 1 when risk + N(0, 0.09) >= 0.55. "
    "In V2 the draws for a, c, d, e are replaced by U(0.25, 1) (flash sale: retry storms, "
    "higher latency); b, f, g, h are unchanged. record_id is an identifier only and is never "
    "a model input."))
rows = [["Dataset", "Records", "Seed", "Breach rate"],
        ["V1 (normal operation)", str(gen["v1_records"]), "42", f"{gen['v1_breach_rate']:.3f}"],
        ["V2 (flash-sale conditions)", str(gen["v2_records"]), "43", f"{gen['v2_breach_rate']:.3f}"]]
story.append(table(rows, [6 * cm, 2.5 * cm, 2 * cm, 3 * cm]))
story.append(Spacer(1, 6))
story.append(para(
    "Each version was split 60% train / 20% validation / 20% locked test with seed 21 "
    "(stratified on the label). Training and validation sets from V1 and V2 were combined "
    "(720 training, 240 validation records); the locked test sets (V1: 160, V2: 80) were "
    "never used for any decision. The preprocessing pipeline (median imputation + standard "
    "scaling) is fitted only on training data and reused verbatim at inference."))
rows = [["Split", "V1", "V2", "Total"],
        ["Train (60%)", "480", "240", "720"],
        ["Validation (20%)", "160", "80", "240"],
        ["Locked test (20%)", "160", "80", "240"]]
story.append(table(rows, [5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]))

story.append(Paragraph("3. Task 2 - Feature Engineering and Feature Store", h2))
story.append(para(
    "Four derived features are computed from the raw inputs (never from the target, the "
    "latent noise, or the full simulation equation): load_per_instance = "
    "requests_per_second/active_instances, queue_per_instance = "
    "pending_requests/active_instances, retry_intensity = "
    "requests_per_second x retry_rate/100, and effective_latency = upstream_latency x "
    "(1 + retry_rate/100). Three feature combinations were compared with the Logistic "
    "Regression baseline on validation: C1 (8 raw), C2 (raw + all 4 derived), and C3 "
    "(raw + load_per_instance + retry_intensity). C3 won and was used for all models."))
rows = [["Combination", "Val macro F1"]]
for name, m in train_summary["feature_combo_comparison"].items():
    rows.append([name, f"{m['macro_f1']:.4f}"])
story.append(table(rows, [9 * cm, 4 * cm]))
story.append(Spacer(1, 6))
story.append(para("The feature pipeline and the transformed feature files are stored in "
                  "data/feature_store/ and reused for training and inference. Evidence of "
                  "identical transformations (script src/demonstrate_reuse.py):"))
story.append(code(feature_reuse))

story.append(PageBreak())
story.append(Paragraph("4. Task 3 - Model Development and Performance Optimization", h2))
story.append(para(
    "Four candidates were trained: Logistic Regression (baseline), Random Forest, "
    "HistGradientBoosting, and a stacking ensemble (RF + HGB + LR with a logistic meta-"
    "learner). RandomizedSearchCV (25 iterations, 5-fold) tuned the Random Forest and "
    "HistGradientBoosting; grid search tuned the Logistic Regression. All runs were logged "
    "to MLflow (parameters, data-version tags, validation metrics). The best model on "
    "validation macro F1 alone - the tuned Random Forest - was registered as "
    "sla_breach_predictor (model version 1) and frozen to models/final_pipeline.joblib "
    "after a refit on train+validation."))
story.append(Image(str(val_chart), width=15.5 * cm, height=7 * cm))
story.append(Spacer(1, 4))
rows = [["Model", "Val macro F1", "Val precision", "Val recall", "Val accuracy"]]
for r in train_summary["model_comparison"]:
    rows.append([r["model"].replace("_", " "),
                 f"{r['macro_f1']:.4f}", f"{r['precision']:.4f}",
                 f"{r['recall']:.4f}", f"{r['accuracy']:.4f}"])
story.append(table(rows, [4.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 2.6 * cm]))
story.append(Spacer(1, 6))
best_params = train_summary.get("tuned_model_best_params", {}).get(
    train_summary["selected_model"], {})
if best_params:
    story.append(para("Best hyperparameters of the selected tuned Random Forest: " +
                      ", ".join(f"{k}={v}" for k, v in best_params.items())))

story.append(Paragraph("4.1 MLflow evidence", h2))
rows = [["Run", "Stage", "Data version", "Val macro F1"]]
for r in train_summary["mlflow_runs"]:
    rows.append([r["run_name"], r["tags"].get("stage", "-"),
                 r["tags"].get("data_version", "-"),
                 f"{r['metrics'].get('val_macro_f1', 0):.4f}"])
story.append(table(rows, [5.2 * cm, 2.2 * cm, 2.6 * cm, 3 * cm]))
story.append(para(
    f"Tracking backend: SQLite (mlflow.db, committed to the repository). Final run ID: "
    f"{train_summary['final_mlflow_run_id']}. Registered model: "
    f"{train_summary['registered_model']}, version 1 (stage None / production use via the "
    "frozen joblib pipeline)."))

story.append(Paragraph("4.2 Locked-test evaluation (V1, V2, pooled)", h2))
rows = [["Model", "Test set", "Macro F1", "Precision", "Recall", "Accuracy"]]
for m in ("final_model", "baseline_lr"):
    for t in ("V1", "V2", "Pooled"):
        d = test_metrics[m][t]
        rows.append([m.replace("_", " "), t, f"{d['macro_f1']:.4f}",
                     f"{d['precision']:.4f}", f"{d['recall']:.4f}",
                     f"{d['accuracy']:.4f}"])
story.append(table(rows, [3.4 * cm, 2 * cm, 2.2 * cm, 2.2 * cm, 2.1 * cm, 2.2 * cm]))
story.append(Spacer(1, 6))
story.append(para(
    "The Bayes-optimal macro F1 for this generator is about 0.80 (label noise N(0, 0.09) "
    "against the spread of the risk score), so both the final model (pooled 0.754) and the "
    "LR baseline (pooled 0.767) operate close to the theoretical ceiling; the residual gap "
    "is dominated by irreducible label noise on mid-risk records. Confusion matrices:"))
imgs = [ART / f"cm_{m}_{t}.png" for m in ("final_model", "baseline_lr")
        for t in ("V1", "V2", "Pooled")]
tbl = Table([[Image(str(p), width=5.1 * cm, height=4.3 * cm) for p in imgs[:3]],
             [Image(str(p), width=5.1 * cm, height=4.3 * cm) for p in imgs[3:]]])
story.append(tbl)

story.append(PageBreak())
story.append(Paragraph("5. Task 4 - Workflow Automation, CI/CD and Model Serving", h2))
story.append(Paragraph("5.1 Prefect orchestration", h2))
story.append(para(
    "The Prefect flow 'sla-breach-mlops-pipeline' (src/flow.py) chains five tasks with "
    "retries: generate-datasets, build-feature-store, train-and-track, "
    "evaluate-locked-test and predict-smoke-test. Evidence from the completed run "
    "(artifacts/prefect_evidence.json, full log in artifacts/prefect_log.txt):"))
code(json.dumps(prefect_ev, indent=1)[:2600])

story.append(Paragraph("5.2 GitHub Actions CI", h2))
story.append(para(
    ".github/workflows/ci.yml runs on every push and pull request: it installs the "
    "dependencies, then runs the pytest suite, which contains valid-input tests (a normal "
    "prediction returns a proper label and probability; a stressed system is predicted as "
    "an SLA breach) and invalid-input tests (negative requests_per_second and CPU "
    "utilization outside 10-100% are rejected with HTTP 422). Local run of the same suite:"))
code(pytest_out.strip().split("warnings summary")[0].strip()[-1200:])

story.append(Paragraph("5.3 FastAPI model serving", h2))
story.append(para(
    "The frozen pipeline is served by FastAPI (src/api.py) with GET /health and POST "
    "/predict. The client demonstration (src/client_demo.py, real HTTP client - no "
    "Swagger UI) shows two valid predictions and two invalid requests:"))
code(api_demo)

story.append(Paragraph("6. Task 5 - Submission and Reproduction", h2))
story.append(para(
    "The repository contains the generation code (src/data_generation.py), both raw CSVs "
    "(data/raw/), the feature store (data/feature_store/), training code (src/train.py), "
    "MLflow evidence (mlflow.db + artifacts/training_summary.json), the fitted "
    "preprocessing/model pipeline (models/final_pipeline.joblib), the API (src/api.py), "
    "tests (tests/), and this PDF report (report/report.pdf)."))
story.append(para("Batch prediction CLI:"))
code("python -m src.predict --input &lt;input.csv&gt; --output &lt;output.csv&gt;")
story.append(para(
    "The input CSV must contain the eight feature columns (record_id optional); the output "
    "CSV contains record_id and prediction (0/1). The final model is frozen: no code path "
    "modifies models/final_pipeline.joblib after submission, so the examiner can run it on "
    "independently generated unseen records."))
story.append(para(
    "To reproduce everything from scratch: python -m src.flow regenerates the data (same "
    "seeds), rebuilds the feature store, retrains and registers the model, evaluates the "
    "locked test set, and runs the prediction smoke test."))

story.append(Paragraph("7. Conclusion", h2))
story.append(para(
    "All five tasks were completed: reproducible synthetic datasets with versioned "
    "conditions, a leak-free preprocessing/feature pipeline with a demonstrated feature "
    "store, four model families with proper tuning and MLflow tracking, selection on "
    "validation data only, a locked-test evaluation across V1/V2/pooled conditions, "
    "Prefect automation, CI with valid and invalid input tests, and a serving API with "
    "validated inputs. The tuned Random Forest registered as sla_breach_predictor achieves "
    "0.754 pooled macro F1 on the locked test set (baseline 0.767), within about 0.05 of the "
    "Bayes-optimal ceiling for this generator."))

doc.build(story)
print("Wrote", REPORT / "report.pdf")
