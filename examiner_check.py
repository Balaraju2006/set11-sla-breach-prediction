"""Simulates the examiner check: generate unseen records (fresh seeds) and run
the frozen model through the batch CLI, then measure performance if labels exist."""
import subprocess
import sys
from src.data_generation import generate_version
from sklearn.metrics import f1_score, accuracy_score

for seed, n, tag in ((1042, 500, "V1"), (1043, 300, "V2")):
    truncated = ["requests_per_second", "pending_requests",
                 "upstream_latency", "retry_rate"] if tag == "V2" else None
    df = generate_version(n, seed, "EX", truncated_cols=truncated)
    df.to_csv("artifacts/examiner_input.csv", index=False)
    r = subprocess.run([sys.executable, "-m", "src.predict",
                        "--input", "artifacts/examiner_input.csv",
                        "--output", "artifacts/examiner_predictions.csv"],
                       capture_output=True, text=True)
    print(tag, "seed", seed, "->", r.stdout.strip() or r.stderr.strip()[:200])
    pred = __import__("pandas").read_csv("artifacts/examiner_predictions.csv")
    y = df["sla_breach"].values
    print(f"  unseen macro F1 = {f1_score(y, pred['prediction'], average='macro'):.4f}, "
          f"accuracy = {accuracy_score(y, pred['prediction']):.4f}")
