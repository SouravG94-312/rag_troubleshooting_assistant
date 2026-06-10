"""Deterministic reranking for retrieved automotive chunks."""

import re
from dataclasses import replace
from datetime import date

from app.retrieval.access_filter import UserContext
from app.retrieval.query_analyzer import QuerySignals
from app.retrieval.retriever import RetrievedChunk


def rerank_chunks(
    chunks: list[RetrievedChunk],
    query: str,
    signals: QuerySignals,
    user_context: UserContext,
) -> list[RetrievedChunk]:
    """Rerank chunks using vector, metadata, keyword, and freshness signals."""
    reranked = []
    for chunk in chunks:
        vector_similarity = 1.0 / (1.0 + max(chunk.distance, 0.0))
        metadata_match = _metadata_match(chunk, signals, user_context)
        keyword_match = _keyword_match(chunk, query, signals)
        freshness_score = _freshness_score(chunk)
        final_score = (
            0.55 * vector_similarity
            + 0.20 * metadata_match
            + 0.15 * keyword_match
            + 0.10 * freshness_score
        )
        reranked.append(
            replace(
                chunk,
                vector_similarity=vector_similarity,
                metadata_match=metadata_match,
                keyword_match=keyword_match,
                freshness_score=freshness_score,
                final_score=final_score,
            )
        )
    return sorted(reranked, key=lambda chunk: chunk.final_score or 0.0, reverse=True)


def _metadata_match(
    chunk: RetrievedChunk, signals: QuerySignals, user_context: UserContext
) -> float:
    comparisons = [
        ("model", signals.model),
        ("year", signals.year),
        ("fault_code", signals.fault_code),
        ("part_number", signals.part_number),
        ("region", user_context.region),
    ]
    present = [(field, value) for field, value in comparisons if value is not None]
    if not present:
        base_score = 0.5
    else:
        matches = 0.0
        for field, expected in present:
            actual = chunk.metadata.get(field)
            if field == "region" and actual == "GLOBAL":
                matches += 0.75
            elif str(actual).lower() == str(expected).lower():
                matches += 1.0
        base_score = matches / len(present)

    intent_chunk_types = {
        "troubleshooting": {"procedure"},
        "warranty": {"heading"},
        "fault_code": {"fault_code"},
        "parts_lookup": {"table_row", "table_summary"},
    }
    expected_chunk_types = intent_chunk_types.get(signals.intent)
    if not expected_chunk_types:
        return base_score
    if chunk.metadata.get("chunk_type") in expected_chunk_types:
        return max(base_score, 0.85)
    return base_score * 0.5


def _keyword_match(chunk: RetrievedChunk, query: str, signals: QuerySignals) -> float:
    text = f"{chunk.document} {' '.join(str(value) for value in chunk.metadata.values())}".lower()
    exact_terms = [
        signals.fault_code,
        signals.part_number,
        signals.model,
    ]
    exact_terms = [term.lower() for term in exact_terms if term]
    query_terms = {
        term.lower()
        for term in re.findall(r"\b[a-zA-Z0-9-]{4,}\b", query)
        if term.lower() not in {"what", "which", "should", "under", "with"}
    }
    scored_terms = exact_terms or list(query_terms)
    if not scored_terms:
        return 0.0
    return sum(1 for term in scored_terms if term in text) / len(scored_terms)


def _freshness_score(chunk: RetrievedChunk) -> float:
    status = str(chunk.metadata.get("doc_status", "")).lower()
    score = 0.65 if status == "active" else 0.15

    effective_date = _parse_date(chunk.metadata.get("effective_date"))
    if effective_date:
        age_years = max((date.today() - effective_date).days / 365.25, 0.0)
        score += max(0.0, 0.25 - min(age_years, 10.0) * 0.025)

    expiry_date = _parse_date(chunk.metadata.get("expiry_date"))
    if expiry_date and expiry_date < date.today():
        score = min(score, 0.2)
    return min(score, 1.0)


def _parse_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None
