"""Run a mock end-to-end query and inspect its saved local trace."""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["RAG_MOCK_MODE"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


def main() -> None:
    request = {
        "query": "My Vela is showing P0335. What should I check?",
        "user_context": {
            "user_id": "observability-test",
            "role": "technician",
            "region": "US",
            "dealer_id": "DLR001",
        },
        "top_k": 5,
    }
    response = TestClient(app).post("/query", json=request)
    response.raise_for_status()
    trace_id = response.json()["trace_id"]
    trace_path = PROJECT_ROOT / "data" / "processed" / "traces" / f"{trace_id}.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    print(f"trace_id: {trace_id}")
    print(f"trace_path: {trace_path}")
    for field in (
        "query_analysis",
        "metadata_filter",
        "raw_retrieved_count",
        "role_filtered_count",
        "confidence",
        "conflicts_detected",
        "latency_ms",
        "error_message",
    ):
        print(f"{field}: {trace[field]}")


if __name__ == "__main__":
    main()
