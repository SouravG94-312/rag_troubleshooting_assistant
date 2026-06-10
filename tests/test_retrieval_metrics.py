"""Tests for retrieval evaluation metrics and fallback relevance matching."""

from app.evaluation import (
    evaluate_dataset,
    evaluate_single_query,
    hit_rate_at_k,
    mrr_at_k,
    precision_at_k,
    recall_at_k,
)


def test_core_retrieval_metrics() -> None:
    relevance = [False, True, False, True]

    assert hit_rate_at_k(relevance, 3) == 1.0
    assert precision_at_k(relevance, 4) == 0.5
    assert recall_at_k(relevance, 2, 3) == 0.5
    assert mrr_at_k(relevance, 3) == 0.5


def test_single_query_falls_back_to_doc_id_when_chunk_ids_are_empty() -> None:
    golden = {
        "query_id": "q001",
        "query": "P0335",
        "expected_relevant_chunk_ids": [],
        "expected_relevant_doc_ids": ["FC-NOV-P0335-001"],
        "expected_keywords": ["P0335"],
    }
    retrieved = [
        {
            "chunk_id": "changed-chunk-id",
            "document": "Fault code P0335",
            "metadata": {"doc_id": "FC-NOV-P0335-001"},
            "final_score": 0.8,
        }
    ]

    result = evaluate_single_query(golden, retrieved, (3, 5))

    assert result["relevance_match_method"] == "doc_id"
    assert result["first_relevant_rank"] == 1
    assert result["hit_rate_at_3"] == 1.0
    assert result["average_retrieved_score"] == 0.8


def test_dataset_evaluation_handles_missing_expected_ids() -> None:
    golden = [
        {
            "query_id": "q001",
            "query": "wheel speed sensor",
            "expected_relevant_chunk_ids": [],
            "expected_relevant_doc_ids": [],
            "expected_keywords": ["wheel speed sensor"],
        }
    ]
    retrieved = {
        "q001": [
            {
                "chunk_id": "chunk-1",
                "document": "Inspect the wheel speed sensor.",
                "metadata": {},
                "distance": 0.25,
            }
        ]
    }

    details, summary = evaluate_dataset(golden, retrieved, (3,))

    assert details[0]["relevance_match_method"] == "keyword"
    assert details[0]["relevant_found"] == 1
    assert summary["metrics"]["k_3"]["hit_rate"] == 1.0
