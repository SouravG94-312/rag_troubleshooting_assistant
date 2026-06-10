"""Vector retrieval from the automotive ChromaDB collection."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.ingestion.chroma_writer import COLLECTION_NAME
from app.ingestion.embedder import Embedder
from app.retrieval.access_filter import UserContext, build_access_filter
from app.retrieval.query_analyzer import QuerySignals, analyze_query

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class RetrievalDiagnostics:
    """Counts, filters, and candidates used during the latest retrieval call."""

    query_analysis: dict[str, Any]
    metadata_filter: dict[str, Any]
    raw_retrieved_count: int
    raw_retrieved_chunks: list[dict[str, Any]]
    role_filtered_count: int
    role_filtered_chunks: list[dict[str, Any]]
    reranked_chunks: list[dict[str, Any]]
    final_context_count: int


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
        self.last_diagnostics = RetrievalDiagnostics({}, {}, 0, [], 0, [], [], 0)

    def retrieve(
        self,
        query: str,
        user_context: UserContext,
        top_k: int = 5,
        rerank: bool = True,
        include_outdated: bool = False,
    ) -> list[RetrievedChunk]:
        """Return the nearest authorized, active chunks for a user query."""
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        signals = analyze_query(query)
        where_filter = build_access_filter(
            user_context, signals, doc_status=None if include_outdated else "active"
        )
        query_analysis = asdict(signals)
        logger.info("query_analysis=%s", query_analysis)
        logger.info("chroma_where_filter=%s", where_filter)
        print(f"query_analysis: {query_analysis}")
        print(f"chroma where_filter: {where_filter}")

        query_embedding = self.embedder.embed([query])[0]
        query_arguments = {
            "query_embeddings": [query_embedding],
            "n_results": top_k * 4,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            query_arguments["where"] = where_filter
        result = self.collection.query(
            **query_arguments
        )
        raw_chunks = _parse_query_result(result)
        role_filtered = [
            chunk for chunk in raw_chunks if _role_allowed(chunk.metadata, user_context.role)
        ]

        from app.retrieval.reranker import rerank_chunks

        reranked = rerank_chunks(role_filtered, query, signals, user_context)
        final_chunks = reranked[:top_k]
        self.last_diagnostics = RetrievalDiagnostics(
            query_analysis=query_analysis,
            metadata_filter=where_filter,
            raw_retrieved_count=len(raw_chunks),
            raw_retrieved_chunks=[asdict(chunk) for chunk in raw_chunks],
            role_filtered_count=len(role_filtered),
            role_filtered_chunks=[asdict(chunk) for chunk in role_filtered],
            reranked_chunks=[asdict(chunk) for chunk in reranked],
            final_context_count=len(final_chunks),
        )
        return final_chunks

    def analyze_and_filter(
        self, query: str, user_context: UserContext
    ) -> tuple[QuerySignals, dict[str, Any]]:
        """Expose the deterministic analysis and filter used by retrieval."""
        signals = analyze_query(query)
        return signals, build_access_filter(user_context, signals)


def _role_allowed(metadata: dict[str, Any], user_role: str) -> bool:
    """Apply role access in Python, allowing missing access metadata for PoC."""
    normalized_role = user_role.strip().lower()
    access_roles = metadata.get("access_roles")
    if access_roles:
        if isinstance(access_roles, list):
            roles = access_roles
        else:
            roles = str(access_roles).split(",")
        return normalized_role in {str(role).strip().lower() for role in roles}

    role_flags = {
        key.removeprefix("role_"): value
        for key, value in metadata.items()
        if key.startswith("role_")
    }
    if role_flags:
        return bool(role_flags.get(normalized_role.replace("-", "_"), False))

    # PoC behavior: chunks with no access metadata are temporarily allowed.
    logger.warning("Allowing chunk with missing access_roles metadata (PoC behavior).")
    return True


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
