"""Run an unfiltered vector query against the configured Chroma collection."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb  # noqa: E402

from app.config import Settings  # noqa: E402
from app.ingestion import COLLECTION_NAME, MockEmbedder, OpenAIEmbedder  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    use_mock = settings.mock_mode or not settings.has_openai_api_key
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

    collection = chromadb.PersistentClient(path=str(chroma_path)).get_collection(
        COLLECTION_NAME
    )
    query = "My Actros 2023 is showing FC-1024 and low engine power. What should I check?"
    results = collection.query(
        query_embeddings=embedder.embed([query]),
        n_results=5,
        include=["documents", "metadatas", "distances"],
    )

    print("Query:", query)
    print("ChromaDB path:", chroma_path)
    print("Collection name:", COLLECTION_NAME)
    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print("-" * 80)
        print(f"ID: {chunk_id}")
        print(f"Distance: {distance:.4f}")
        print(f"Metadata: {metadata}")
        print(f"Document: {document[:500]}")


if __name__ == "__main__":
    main()
