"""Run the existing Phase 1-9 workflow in local mock mode."""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COMMANDS = [
    ["scripts/load_documents.py"],
    ["scripts/chunk_documents.py"],
    ["scripts/ingest_to_chroma.py", "--mock"],
    ["scripts/test_retrieval.py", "--mock"],
    ["scripts/test_end_to_end_query.py"],
]


def main() -> None:
    env = {**os.environ, "RAG_MOCK_MODE": "true"}
    for arguments in COMMANDS:
        command = [sys.executable, *arguments]
        print(f"\nRunning: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
    print("\nSmoke test completed successfully.")


if __name__ == "__main__":
    main()
