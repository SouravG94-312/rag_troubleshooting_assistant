"""Run sample vector retrieval queries against local ChromaDB."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.ingestion import MockEmbedder, OpenAIEmbedder  # noqa: E402
from app.retrieval import ChromaRetriever, UserContext  # noqa: E402

SAMPLE_QUERIES = [
    ("Fault code", "My Vela is showing P0335. What should I check?"),
    ("Warranty", "What is covered by the powertrain warranty in US?"),
    ("Parts compatibility", "Is part NSM-CKP-2204 compatible with Vela?"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic local embeddings and data/chroma_mock.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()
    use_mock = args.mock or settings.mock_mode or not settings.has_openai_api_key
    if use_mock and not args.mock and not settings.mock_mode:
        print("OPENAI_API_KEY is not configured; using the mock Chroma collection.")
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

    retriever = ChromaRetriever(embedder, chroma_path)
    authorized_user = UserContext("demo-user", "technician", "US", "dealer-001")

    for label, query in SAMPLE_QUERIES:
        _print_results(retriever, label, query, authorized_user, args.top_k)

    unauthorized_user = UserContext("guest-user", "guest", "US", "public")
    _print_results(
        retriever,
        "Unauthorized role",
        "My Vela is showing P0335.",
        unauthorized_user,
        args.top_k,
    )


def _print_results(
    retriever: ChromaRetriever,
    label: str,
    query: str,
    user: UserContext,
    top_k: int,
) -> None:
    signals, where = retriever.analyze_and_filter(query, user)
    results = retriever.retrieve(query, user, top_k)
    print(f"\n{label}: {query}")
    print(f"Signals: {json.dumps(asdict(signals))}")
    print(f"Filter: {json.dumps(where)}")
    print(f"Results: {len(results)}")
    for result in results:
        print(
            f"- {result.chunk_id} | distance={result.distance:.4f} | "
            f"metadata={json.dumps(result.metadata, sort_keys=True)}"
        )
        print(f"  {result.document[:180]}...")


if __name__ == "__main__":
    main()
