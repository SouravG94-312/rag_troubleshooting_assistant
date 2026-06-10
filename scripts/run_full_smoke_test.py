"""Run the stabilized end-to-end project workflow in deterministic mock mode."""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STEPS = [
    ("Document loading", ["scripts/load_documents.py"]),
    ("Document chunking", ["scripts/chunk_documents.py"]),
    ("Chroma ingestion", ["scripts/ingest_to_chroma.py", "--mock"]),
    ("Retrieval test", ["scripts/test_retrieval.py", "--mock"]),
    ("End-to-end query", ["scripts/test_end_to_end_query.py"]),
    ("Trace verification", ["scripts/test_observability.py"]),
    ("Retrieval evaluation", ["scripts/run_retrieval_evaluation.py", "--mock"]),
    ("Generation evaluation", ["scripts/run_generation_evaluation.py", "--mock"]),
]


def main() -> None:
    env = {**os.environ, "RAG_MOCK_MODE": "true", "PYTHONDONTWRITEBYTECODE": "1"}
    completed: list[str] = []

    for label, arguments in STEPS:
        command = [sys.executable, *arguments]
        print(f"\n[RUN] {label}: {' '.join(command)}", flush=True)
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
        if result.returncode != 0:
            print(
                f"\n[FAILED] {label} exited with code {result.returncode}.",
                file=sys.stderr,
                flush=True,
            )
            print(f"Completed steps: {', '.join(completed) or 'none'}", file=sys.stderr)
            raise SystemExit(result.returncode)
        completed.append(label)
        print(f"[PASS] {label}", flush=True)

    print(f"\nFull smoke test passed all {len(completed)} steps.")


if __name__ == "__main__":
    main()
