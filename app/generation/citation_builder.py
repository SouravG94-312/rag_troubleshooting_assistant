"""Build user-facing citations from retrieved chunk metadata."""

from typing import Any

from app.retrieval import RetrievedChunk


def build_citation(chunk: RetrievedChunk) -> dict[str, Any]:
    """Create a compact citation containing available source fields."""
    metadata = chunk.metadata
    citation = {
        key: metadata[key]
        for key in (
            "source_file",
            "title",
            "section_title",
            "version",
            "effective_date",
            "page",
        )
        if metadata.get(key) is not None
    }
    citation["chunk_id"] = chunk.chunk_id
    return citation


def build_citations(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """Build citations while preserving chunk order."""
    return [build_citation(chunk) for chunk in chunks]
