"""Tests for reranking, freshness, and conflict resolution."""

from app.retrieval import (
    RetrievedChunk,
    UserContext,
    analyze_query,
    rerank_chunks,
    resolve_conflicts,
)


def policy_chunk(
    chunk_id: str,
    status: str,
    version: str,
    effective_date: str,
    expiry_date: str,
    distance: float,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document="Northstar powertrain warranty covered components.",
        metadata={
            "title": "Northstar Motors Powertrain Limited Warranty",
            "section_title": "Covered Components",
            "doc_status": status,
            "version": version,
            "effective_date": effective_date,
            "expiry_date": expiry_date,
            "region": "US",
        },
        distance=distance,
    )


def test_active_latest_policy_ranks_above_outdated_policy() -> None:
    user = UserContext("user-1", "warranty_admin", "US", "dealer-1")
    query = "What does the Northstar powertrain warranty cover?"
    chunks = [
        policy_chunk("old", "outdated", "1.0", "2020-01-01", "2022-12-31", 0.1),
        policy_chunk("new", "active", "2.0", "2023-01-01", "2028-12-31", 0.2),
    ]

    reranked = rerank_chunks(chunks, query, analyze_query(query), user)

    assert reranked[0].chunk_id == "new"
    assert reranked[0].final_score > reranked[1].final_score
    assert reranked[0].freshness_score > reranked[1].freshness_score


def test_conflict_resolver_selects_active_latest_policy() -> None:
    user = UserContext("user-1", "warranty_admin", "US", "dealer-1")
    query = "What does the Northstar powertrain warranty cover?"
    chunks = rerank_chunks(
        [
            policy_chunk("old", "outdated", "1.0", "2020-01-01", "2022-12-31", 0.1),
            policy_chunk("new", "active", "2.0", "2023-01-01", "2028-12-31", 0.2),
        ],
        query,
        analyze_query(query),
        user,
    )

    resolution = resolve_conflicts(chunks, user)

    assert [chunk.chunk_id for chunk in resolution.selected_context_chunks] == ["new"]
    assert [chunk.chunk_id for chunk in resolution.outdated_or_conflicting_chunks] == ["old"]
    assert resolution.conflict_summary


def test_metadata_and_keyword_matches_reward_exact_part_number() -> None:
    user = UserContext("user-1", "technician", "US", "dealer-1")
    query = "Is part NSM-CKP-2204 compatible with Vela?"
    signals = analyze_query(query)
    chunks = [
        RetrievedChunk(
            "match",
            "Part NSM-CKP-2204 is compatible with Vela.",
            {
                "part_number": "NSM-CKP-2204",
                "model": "Vela",
                "region": "GLOBAL",
                "doc_status": "active",
            },
            0.4,
        ),
        RetrievedChunk(
            "other",
            "A different vehicle part.",
            {"region": "GLOBAL", "doc_status": "active"},
            0.4,
        ),
    ]

    reranked = rerank_chunks(chunks, query, signals, user)

    assert reranked[0].chunk_id == "match"
    assert reranked[0].metadata_match > reranked[1].metadata_match
    assert reranked[0].keyword_match > reranked[1].keyword_match


def test_fault_code_intent_prefers_fault_code_chunk_over_policy() -> None:
    user = UserContext("user-1", "technician", "US", "dealer-1")
    query = "My Actros 2023 is showing FC-1024."
    signals = analyze_query(query)
    chunks = [
        RetrievedChunk(
            "policy",
            "Powertrain policy text.",
            {"chunk_type": "heading", "region": "US", "doc_status": "active"},
            0.1,
        ),
        RetrievedChunk(
            "fault",
            "Fault-code diagnostic procedure.",
            {"chunk_type": "fault_code", "region": "GLOBAL", "doc_status": "active"},
            0.5,
        ),
    ]

    reranked = rerank_chunks(chunks, query, signals, user)

    assert reranked[0].chunk_id == "fault"
