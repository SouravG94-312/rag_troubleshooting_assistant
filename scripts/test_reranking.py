"""Demonstrate reranking and conflict resolution with warranty versions."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.ingestion import MockEmbedder, OpenAIEmbedder  # noqa: E402
from app.retrieval import ChromaRetriever, UserContext, resolve_conflicts  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()
    use_mock = args.mock or settings.mock_mode or not settings.has_openai_api_key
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

    user = UserContext("warranty-user", "warranty_admin", "US", "dealer-001")
    retriever = ChromaRetriever(embedder, chroma_path)
    results = retriever.retrieve(
        "What does the Northstar powertrain warranty cover?",
        user,
        top_k=20,
        rerank=True,
        include_outdated=True,
    )

    print("Reranked results:")
    for result in results:
        print(
            f"- score={result.final_score:.4f} status={result.metadata.get('doc_status')} "
            f"version={result.metadata.get('version')} "
            f"section={result.metadata.get('section_title')} id={result.chunk_id}"
        )

    resolution = resolve_conflicts(results, user)
    print("\nSelected context chunks:")
    for result in resolution.selected_context_chunks:
        print(f"- {result.chunk_id} ({result.metadata.get('version')})")
    print("\nOutdated or conflicting chunks:")
    for result in resolution.outdated_or_conflicting_chunks:
        print(f"- {result.chunk_id} ({result.metadata.get('version')})")
    print("\nConflict summary:")
    for summary in resolution.conflict_summary:
        print(f"- {summary}")


if __name__ == "__main__":
    main()
