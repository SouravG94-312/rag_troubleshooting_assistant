"""Run an end-to-end FastAPI query using local mock embeddings and generation."""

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
            "user_id": "u001",
            "role": "technician",
            "region": "US",
            "dealer_id": "DLR001",
        },
        "top_k": 5,
    }
    response = TestClient(app).post("/query", json=request)
    print(f"Status: {response.status_code}")
    print(response.json())


if __name__ == "__main__":
    main()
