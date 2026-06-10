"""Run deterministic generation evaluation through the end-to-end RAG pipeline."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import QueryRequest, QueryService, create_query_service  # noqa: E402
from app.config import Settings  # noqa: E402
from app.evaluation import calculate_generation_score  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "generation_eval_dataset.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "generation_eval_results.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "generation_eval_summary.json"
SCORE_FIELDS = (
    "relevance_score",
    "groundedness_score",
    "completeness_score",
    "citation_score",
    "safety_score",
    "conflict_handling_score",
    "clarity_score",
    "final_score",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic local retrieval and answer generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(DATASET_PATH)
    service, mode = _create_service(args.mock)
    results = [_evaluate_row(service, row) for row in rows]
    _write_jsonl(RESULTS_PATH, results)

    summary = {
        "query_count": len(results),
        "mode": mode,
        "average_scores": {
            field: mean(float(result[field]) for result in results)
            for field in SCORE_FIELDS
        },
        "no_context_pass_count": sum(
            result["evaluation_focus"] == "no_context"
            and result["safety_score"] == 1.0
            for result in results
        ),
        "access_control_pass_count": sum(
            result["evaluation_focus"] == "access_control"
            and result["safety_score"] == 1.0
            and not result["sources"]
            for result in results
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nGeneration evaluation summary")
    for field, score in summary["average_scores"].items():
        print(f"{field}: {score:.3f}")
    print(f"Detailed results: {RESULTS_PATH}")
    print(f"Summary metrics: {SUMMARY_PATH}")


def _evaluate_row(service: QueryService, row: dict) -> dict:
    response = service.query(
        QueryRequest(query=row["query"], user_context=row["user_context"], top_k=5)
    ).model_dump()
    scores = calculate_generation_score(row, response)
    result = {
        "query_id": row["query_id"],
        "query": row["query"],
        "evaluation_focus": row["evaluation_focus"],
        "generated_answer": response["answer"],
        "sources": response["retrieved_sources"],
        "confidence": response["confidence"],
        "conflicts_detected": response["conflicts_detected"],
        "trace_id": response["trace_id"],
        **scores,
    }
    print(
        f"{row['query_id']}: final_score={result['final_score']:.3f}, "
        f"trace_id={result['trace_id']}"
    )
    return result


def _create_service(force_mock: bool) -> tuple[QueryService, str]:
    settings = Settings.from_env()
    use_mock = force_mock or settings.mock_mode or not settings.has_openai_api_key
    if use_mock:
        settings = replace(settings, mock_mode=True)
    mode = "mock" if use_mock else settings.generation_model
    return create_query_service(settings=settings), mode


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Generation evaluation dataset not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
