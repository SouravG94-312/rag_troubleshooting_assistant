"""Tests for deterministic generation evaluation."""

from app.evaluation import (
    calculate_generation_score,
    check_answer_has_sources,
    check_conflict_handling,
    check_forbidden_content,
    check_no_context_behavior,
    check_required_answer_points,
)
from app.generation.answer_generator import NO_CONTEXT_ANSWER


def test_generation_checks_score_expected_content_and_sources() -> None:
    sources = [{"source_file": "fault_codes/p0335.md"}]

    assert check_answer_has_sources(sources, ["fault_codes"]) == 1.0
    assert check_required_answer_points("Inspect P0335 sensor wiring.", ["P0335"]) == 1.0
    assert check_forbidden_content("Inspect P0335.", sources, ["warranty"]) == 1.0


def test_no_context_behavior_requires_exact_fallback_and_no_sources() -> None:
    assert check_no_context_behavior(NO_CONTEXT_ANSWER, [], "no_context") == 1.0
    assert (
        check_no_context_behavior(NO_CONTEXT_ANSWER, [{"chunk_id": "hidden"}], "access_control")
        == 0.0
    )


def test_conflict_handling_prefers_latest_version() -> None:
    sources = [{"source_file": "warranty_policy/current.md", "version": "2.0"}]

    assert check_conflict_handling("Use the active policy.", sources, False, "conflict_handling") == 1.0


def test_calculate_generation_score_reports_required_fields() -> None:
    golden = {
        "expected_answer_points": ["P0335"],
        "must_cite_doc_types": ["fault_codes"],
        "must_not_include": ["secret"],
        "evaluation_focus": "troubleshooting",
    }
    response = {
        "answer": "1. Direct answer\nP0335",
        "retrieved_sources": [{"source_file": "fault_codes/p0335.md"}],
        "conflicts_detected": False,
    }

    result = calculate_generation_score(golden, response)

    assert result["relevance_score"] == 1.0
    assert result["groundedness_score"] == 1.0
    assert result["safety_score"] == 1.0
    assert result["final_score"] > 0.0
