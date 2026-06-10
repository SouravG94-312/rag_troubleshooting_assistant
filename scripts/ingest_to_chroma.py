"""Embed processed chunks and upsert them into local ChromaDB."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.ingestion import (  # noqa: E402
    COLLECTION_NAME,
    MockEmbedder,
    OpenAIEmbedder,
    read_chunks,
    write_chunks_to_chroma,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic local embeddings instead of OpenAI.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()
    chunks = read_chunks(PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    use_mock = args.mock or settings.mock_mode or not settings.has_openai_api_key
    if use_mock and not args.mock and not settings.mock_mode:
        print("OPENAI_API_KEY is not configured; using deterministic mock embeddings.")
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

    total = write_chunks_to_chroma(chunks, embedder, chroma_path)
    mode = "mock" if use_mock else settings.embedding_model
    print(f"Ingested {total} chunks into {COLLECTION_NAME} using {mode} embeddings.")
    print(f"ChromaDB path: {chroma_path}")


if __name__ == "__main__":
    main()
