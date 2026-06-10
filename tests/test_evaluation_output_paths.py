"""Ensure evaluation writers create missing output directories."""

from scripts.run_generation_evaluation import _write_jsonl as write_generation_jsonl
from scripts.run_retrieval_evaluation import _write_jsonl as write_retrieval_jsonl


def test_evaluation_writers_create_missing_parent_directories(tmp_path) -> None:
    retrieval_path = tmp_path / "retrieval" / "results.jsonl"
    generation_path = tmp_path / "generation" / "results.jsonl"

    write_retrieval_jsonl(retrieval_path, [{"query_id": "q001"}])
    write_generation_jsonl(generation_path, [{"query_id": "g001"}])

    assert retrieval_path.read_text(encoding="utf-8").strip()
    assert generation_path.read_text(encoding="utf-8").strip()
