"""Inspect the configured ChromaDB collection."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb  # noqa: E402

from app.config import Settings  # noqa: E402
from app.ingestion import COLLECTION_NAME  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    chroma_path = Path(settings.chroma_db_path)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path
    if settings.mock_mode or not settings.has_openai_api_key:
        chroma_path = chroma_path.with_name(f"{chroma_path.name}_mock")

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection(COLLECTION_NAME)

    print("ChromaDB path:", chroma_path)
    print("Collection name:", COLLECTION_NAME)
    print("Total chunks:", collection.count())

    results = collection.peek(limit=5)
    print("\nSample IDs:")
    print(results.get("ids"))

    print("\nSample documents:")
    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        print("-" * 80)
        print("ID:", chunk_id)
        print(document[:500])
        print("Metadata:", metadata)


if __name__ == "__main__":
    main()
