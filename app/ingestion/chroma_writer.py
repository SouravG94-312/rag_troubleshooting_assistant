"""Read processed chunks, embed them, and upsert them into ChromaDB."""

import json
from pathlib import Path
from typing import Any

from app.ingestion.embedder import Embedder

COLLECTION_NAME = "automotive_rag_chunks"


def read_chunks(chunks_path: str | Path) -> list[dict[str, Any]]:
    """Read chunk records from a JSONL file."""
    path = Path(chunks_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Chunk file not found: {path}. Run python scripts/chunk_documents.py first."
        )

    chunks = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}.") from error
    return chunks


def write_chunks_to_chroma(
    chunks: list[dict[str, Any]],
    embedder: Embedder,
    chroma_db_path: str | Path,
    batch_size: int = 50,
    collection: Any | None = None,
) -> int:
    """Embed and upsert chunks into the configured Chroma collection."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    target_collection = collection or _get_collection(chroma_db_path)
    ingested = 0

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        documents = [chunk["chunk_text"] for chunk in batch]
        embeddings = embedder.embed(documents)
        if len(embeddings) != len(batch):
            raise ValueError("Embedder returned a different number of embeddings than texts.")

        target_collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],
            documents=documents,
            metadatas=[_prepare_metadata(chunk) for chunk in batch],
            embeddings=embeddings,
        )
        ingested += len(batch)

    return ingested


def _get_collection(chroma_db_path: str | Path) -> Any:
    try:
        import chromadb
    except ImportError as error:
        raise RuntimeError(
            "The chromadb package is not installed. Run: pip install -r requirements.txt"
        ) from error

    client = chromadb.PersistentClient(path=str(chroma_db_path))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _prepare_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Flatten chunk metadata to Chroma-supported scalar values."""
    combined = {
        **chunk.get("metadata", {}),
        "doc_id": chunk["doc_id"],
        "chunk_type": chunk["chunk_type"],
        "word_count": chunk["word_count"],
    }
    combined.setdefault("doc_status", "active")
    combined.setdefault("region", "GLOBAL")
    prepared: dict[str, str | int | float | bool] = {}
    for key, value in combined.items():
        if value is None:
            continue
        if key == "access_roles":
            roles = value if isinstance(value, list) else str(value).split(",")
            prepared["access_roles"] = ", ".join(
                str(role).strip() for role in roles if str(role).strip()
            )
            for role in roles:
                normalized_role = _metadata_key(str(role))
                if normalized_role:
                    prepared[f"role_{normalized_role}"] = True
            continue
        if key == "year" and isinstance(value, str) and value.isdigit():
            prepared[key] = int(value)
            continue
        if isinstance(value, (str, int, float, bool)):
            prepared[key] = value
        else:
            prepared[key] = json.dumps(value, sort_keys=True)
    return prepared


def _metadata_key(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value.lower()).strip("_")
