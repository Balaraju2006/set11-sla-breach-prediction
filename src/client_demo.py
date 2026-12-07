"""API client demo (no Swagger UI): two valid predictions + one invalid request.

Start the server first:  python -m uvicorn src.api:app --port 8000
Then run:                python -m src.client_demo
"""
import sys
from pathlib import Path
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE_URL = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parent.parent / "artifacts" / "api_demo.txt"

VALID_1 = {
    "requests_per_second": 1450, "cpu_utilization": 88, "pending_requests": 900,
    "upstream_latency": 700, "retry_rate": 28, "active_instances": 4,
    "cache_hit_rate": 22, "promotion_active": 1,
}
VALID_2 = {
    "requests_per_second": 120, "cpu_utilization": 25, "pending_requests": 40,
    "upstream_latency": 95, "retry_rate": 2, "active_instances": 16,
    "cache_hit_rate": 90, "promotion_active": 0,
}
INVALID_1 = {
    "requests_per_second": -50, "cpu_utilization": 88, "pending_requests": 900,
    "upstream_latency": 700, "retry_rate": 28, "active_instances": 4,
    "cache_hit_rate": 22, "promotion_active": 1,
}
INVALID_2 = {
    "requests_per_second": 500, "cpu_utilization": 150, "pending_requests": 100,
    "upstream_latency": 300, "retry_rate": 10, "active_instances": 8,
    "cache_hit_rate": 50, "promotion_active": 0,
}


def main():
    lines = []
    with httpx.Client(base_url=BASE_URL, timeout=10) as client:
        r = client.get("/health")
        lines.append(f"GET /health -> {r.status_code} {r.json()}")

        r = client.post("/predict", json=VALID_1)
        lines.append(f"\nVALID 1 (high load, retries): {VALID_1['requests_per_second']} rps")
        lines.append(f"POST /predict -> {r.status_code} {r.json()}")

        r = client.post("/predict", json=VALID_2)
        lines.append(f"\nVALID 2 (calm period): {VALID_2['requests_per_second']} rps")
        lines.append(f"POST /predict -> {r.status_code} {r.json()}")

        r = client.post("/predict", json=INVALID_1)
        lines.append("\nINVALID 1 (negative requests_per_second = -50)")
        lines.append(f"POST /predict -> {r.status_code} {r.json()}")

        r = client.post("/predict", json=INVALID_2)
        lines.append("\nINVALID 2 (cpu_utilization = 150, outside 10-100)")
        lines.append(f"POST /predict -> {r.status_code} {r.json()}")

    text = "\n".join(lines)
    print(text)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
