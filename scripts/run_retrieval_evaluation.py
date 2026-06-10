"""Evaluate Chroma retrieval against the local golden query dataset."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.evaluation import evaluate_dataset  # noqa: E402
from app.ingestion import MockEmbedder, OpenAIEmbedder  # noqa: E402
from app.retrieval import ChromaRetriever, UserContext  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_golden_dataset.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval_results.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval_summary.json"
K_VALUES = (3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic local embeddings and data/chroma_mock.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    golden_rows = _read_jsonl(GOLDEN_PATH)
    retriever, mode = _create_retriever(args.mock)
    retrieved_by_query: dict[str, list[dict]] = {}

    for row in golden_rows:
        context = UserContext(**row["user_context"])
        chunks = retriever.retrieve(
            row["query"],
            context,
            top_k=max(K_VALUES),
            rerank=True,
        )
        retrieved_by_query[row["query_id"]] = [asdict(chunk) for chunk in chunks]
        print(f"{row['query_id']}: retrieved {len(chunks)} chunks")

    details, summary = evaluate_dataset(golden_rows, retrieved_by_query, K_VALUES)
    summary["mode"] = mode
    _write_jsonl(RESULTS_PATH, details)
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\nRetrieval evaluation summary")
    for k in K_VALUES:
        metrics = summary["metrics"][f"k_{k}"]
        print(
            f"K={k}: hit_rate={metrics['hit_rate']:.3f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, mrr={metrics['mrr']:.3f}, "
            f"avg_score={_format_score(metrics['average_retrieved_score'])}"
        )
    print(f"Detailed results: {RESULTS_PATH}")
    print(f"Summary metrics: {SUMMARY_PATH}")


def _create_retriever(force_mock: bool) -> tuple[ChromaRetriever, str]:
    settings = Settings.from_env()
    use_mock = force_mock or settings.mock_mode or not settings.has_openai_api_key
    embedder = (
        MockEmbedder()
        if use_mock
        else OpenAIEmbedder(settings.openai_api_key, settings.embedding_model)
    )
    chroma_path = Path(settings.chroma_db_path)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path
    if use_mock:
        chroma_path = chroma_path.with_name(f"{chroma_path.name}_mock")
    mode = "mock" if use_mock else settings.embedding_model
    return ChromaRetriever(embedder, chroma_path), mode


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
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


def _format_score(score: float | None) -> str:
    return f"{score:.3f}" if score is not None else "n/a"


if __name__ == "__main__":
    main()
