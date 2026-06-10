"""Tests for embedding and ChromaDB ingestion without network calls."""

import json
from pathlib import Path

from app.ingestion import MockEmbedder, read_chunks, write_chunks_to_chroma
from app.ingestion.chroma_writer import COLLECTION_NAME as WRITER_COLLECTION_NAME
from app.retrieval.retriever import COLLECTION_NAME as RETRIEVER_COLLECTION_NAME


class FakeCollection:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def upsert(self, **kwargs) -> None:
        self.calls.append(kwargs)


def test_ingestion_and_retrieval_share_collection_name() -> None:
    assert WRITER_COLLECTION_NAME == RETRIEVER_COLLECTION_NAME == "automotive_rag_chunks"


def test_mock_embedder_is_deterministic() -> None:
    embedder = MockEmbedder(dimensions=8)

    first = embedder.embed(["same text"])[0]
    second = embedder.embed(["same text"])[0]

    assert first == second
    assert len(first) == 8


def test_read_chunks_and_upsert_in_batches(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    records = [
        {
            "chunk_id": f"chunk-{index}",
            "doc_id": "doc-1",
            "chunk_text": f"text {index}",
            "chunk_type": "heading",
            "metadata": {
                "heading_path": ["Guide", f"Section {index}"],
                "access_roles": "technician, service_advisor",
                "year": "2023",
            },
            "word_count": 2,
        }
        for index in range(3)
    ]
    chunks_path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )
    collection = FakeCollection()

    total = write_chunks_to_chroma(
        read_chunks(chunks_path),
        MockEmbedder(dimensions=4),
        tmp_path / "chroma",
        batch_size=2,
        collection=collection,
    )

    assert total == 3
    assert len(collection.calls) == 2
    assert collection.calls[0]["ids"] == ["chunk-0", "chunk-1"]
    assert collection.calls[0]["documents"] == ["text 0", "text 1"]
    assert collection.calls[0]["metadatas"][0]["heading_path"] == '["Guide", "Section 0"]'
    assert collection.calls[0]["metadatas"][0]["role_technician"] is True
    assert collection.calls[0]["metadatas"][0]["role_service_advisor"] is True
    assert collection.calls[0]["metadatas"][0]["access_roles"] == "technician, service_advisor"
    assert collection.calls[0]["metadatas"][0]["region"] == "GLOBAL"
    assert collection.calls[0]["metadatas"][0]["doc_status"] == "active"
    assert collection.calls[0]["metadatas"][0]["year"] == 2023
    assert len(collection.calls[0]["embeddings"][0]) == 4
