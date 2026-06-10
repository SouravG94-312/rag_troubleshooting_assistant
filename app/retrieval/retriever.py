"""Vector retrieval from the automotive ChromaDB collection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ingestion.chroma_writer import COLLECTION_NAME
from app.ingestion.embedder import Embedder
from app.retrieval.access_filter import UserContext, build_access_filter
from app.retrieval.query_analyzer import QuerySignals, analyze_query


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by vector search."""

    chunk_id: str
    document: str
    metadata: dict[str, Any]
    distance: float
    vector_similarity: float | None = None
    metadata_match: float | None = None
    keyword_match: float | None = None
    freshness_score: float | None = None
    final_score: float | None = None


class ChromaRetriever:
    """Analyze, embed, filter, and retrieve chunks from ChromaDB."""

    def __init__(
        self,
        embedder: Embedder,
        chroma_db_path: str | Path,
        collection: Any | None = None,
    ) -> None:
        self.embedder = embedder
        self.collection = collection or _get_collection(chroma_db_path)

    def retrieve(
        self,
        query: str,
        user_context: UserContext,
        top_k: int = 5,
        rerank: bool = False,
        include_outdated: bool = False,
    ) -> list[RetrievedChunk]:
        """Return the nearest authorized, active chunks for a user query."""
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        signals = analyze_query(query)
        where = build_access_filter(
            user_context, signals, doc_status=None if include_outdated else "active"
        )
        query_embedding = self.embedder.embed([query])[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 3 if rerank else top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        chunks = _parse_query_result(result)
        if rerank:
            from app.retrieval.reranker import rerank_chunks

            return rerank_chunks(chunks, query, signals, user_context)[:top_k]
        return chunks

    def analyze_and_filter(
        self, query: str, user_context: UserContext
    ) -> tuple[QuerySignals, dict[str, Any]]:
        """Expose the deterministic analysis and filter used by retrieval."""
        signals = analyze_query(query)
        return signals, build_access_filter(user_context, signals)


def _get_collection(chroma_db_path: str | Path) -> Any:
    try:
        import chromadb
    except ImportError as error:
        raise RuntimeError(
            "The chromadb package is not installed. Run: pip install -r requirements.txt"
        ) from error

    client = chromadb.PersistentClient(path=str(chroma_db_path))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as error:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' was not found. "
            "Run python scripts/ingest_to_chroma.py first."
        ) from error


def _parse_query_result(result: dict[str, Any]) -> list[RetrievedChunk]:
    ids = _first_result_list(result.get("ids"))
    documents = _first_result_list(result.get("documents"))
    metadatas = _first_result_list(result.get("metadatas"))
    distances = _first_result_list(result.get("distances"))

    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            document=document,
            metadata=metadata or {},
            distance=float(distance),
        )
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        )
    ]


def _first_result_list(value: Any) -> list[Any]:
    if not value:
        return []
    return value[0]
