"""Transparent retrieval metrics for golden-query evaluation."""

from __future__ import annotations

from statistics import mean
from typing import Any, Iterable


def hit_rate_at_k(relevance: list[bool], k: int) -> float:
    """Return 1 when at least one relevant result appears in the top K."""

    return float(any(relevance[:k]))


def precision_at_k(relevance: list[bool], k: int) -> float:
    """Return the proportion of the top K results that are relevant."""

    if k <= 0:
        return 0.0
    return sum(relevance[:k]) / k


def recall_at_k(relevance: list[bool], relevant_total: int, k: int) -> float:
    """Return the proportion of expected relevant items found in the top K."""

    if relevant_total <= 0:
        return 0.0
    return min(sum(relevance[:k]) / relevant_total, 1.0)


def mrr_at_k(relevance: list[bool], k: int) -> float:
    """Return reciprocal rank of the first relevant result within the top K."""

    for rank, is_relevant in enumerate(relevance[:k], start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def evaluate_single_query(
    golden_row: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
    k_values: Iterable[int] = (3, 5, 10),
) -> dict[str, Any]:
    """Evaluate one retrieved ranking against chunk, document, or keyword labels."""

    k_values = sorted(set(k_values))
    relevance, match_method, relevant_total = _relevance_labels(
        golden_row, retrieved_chunks
    )
    scores = [_available_score(chunk) for chunk in retrieved_chunks]
    available_scores = [score for score in scores if score is not None]
    first_relevant_rank = next(
        (rank for rank, relevant in enumerate(relevance, start=1) if relevant),
        None,
    )

    result: dict[str, Any] = {
        "query_id": golden_row["query_id"],
        "query": golden_row["query"],
        "intent": golden_row.get("intent"),
        "retrieved_chunk_ids": [chunk.get("chunk_id") for chunk in retrieved_chunks],
        "retrieved_doc_ids": [_doc_id(chunk) for chunk in retrieved_chunks],
        "relevant_found": sum(relevance),
        "first_relevant_rank": first_relevant_rank,
        "relevance_match_method": match_method,
        "average_retrieved_score": (
            mean(available_scores) if available_scores else None
        ),
    }
    for k in k_values:
        result[f"hit_rate_at_{k}"] = hit_rate_at_k(relevance, k)
        result[f"precision_at_{k}"] = precision_at_k(relevance, k)
        result[f"recall_at_{k}"] = recall_at_k(relevance, relevant_total, k)
        result[f"mrr_at_{k}"] = mrr_at_k(relevance, k)
    return result


def evaluate_dataset(
    golden_rows: list[dict[str, Any]],
    retrieved_by_query: dict[str, list[dict[str, Any]]],
    k_values: Iterable[int] = (3, 5, 10),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all golden queries and return detailed and aggregate metrics."""

    k_values = sorted(set(k_values))
    details = [
        evaluate_single_query(
            row,
            retrieved_by_query.get(row["query_id"], []),
            k_values,
        )
        for row in golden_rows
    ]
    summary: dict[str, Any] = {"query_count": len(details), "metrics": {}}
    for k in k_values:
        summary["metrics"][f"k_{k}"] = {
            "hit_rate": _average(details, f"hit_rate_at_{k}"),
            "precision": _average(details, f"precision_at_{k}"),
            "recall": _average(details, f"recall_at_{k}"),
            "mrr": _average(details, f"mrr_at_{k}"),
            "average_retrieved_score": _average(
                details, "average_retrieved_score", ignore_none=True
            ),
        }
    return details, summary


def _relevance_labels(
    golden_row: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[list[bool], str, int]:
    expected_chunks = set(golden_row.get("expected_relevant_chunk_ids") or [])
    expected_docs = set(golden_row.get("expected_relevant_doc_ids") or [])
    keywords = [
        str(keyword).lower()
        for keyword in golden_row.get("expected_keywords") or []
        if str(keyword).strip()
    ]

    if expected_chunks:
        return (
            [chunk.get("chunk_id") in expected_chunks for chunk in retrieved_chunks],
            "chunk_id",
            len(expected_chunks),
        )
    if expected_docs:
        return (
            [_doc_id(chunk) in expected_docs for chunk in retrieved_chunks],
            "doc_id",
            len(expected_docs),
        )
    if keywords:
        return (
            [
                any(keyword in str(chunk.get("document", "")).lower() for keyword in keywords)
                for chunk in retrieved_chunks
            ],
            "keyword",
            1,
        )
    return [False] * len(retrieved_chunks), "none", 0


def _doc_id(chunk: dict[str, Any]) -> str | None:
    return chunk.get("doc_id") or (chunk.get("metadata") or {}).get("doc_id")


def _available_score(chunk: dict[str, Any]) -> float | None:
    for key in ("final_score", "vector_similarity", "similarity_score"):
        score = chunk.get(key)
        if score is not None:
            return float(score)
    distance = chunk.get("distance")
    return 1.0 / (1.0 + float(distance)) if distance is not None else None


def _average(
    rows: list[dict[str, Any]], key: str, ignore_none: bool = False
) -> float | None:
    values = [row.get(key) for row in rows]
    if ignore_none:
        values = [value for value in values if value is not None]
    if not values:
        return None if ignore_none else 0.0
    return mean(float(value or 0.0) for value in values)
