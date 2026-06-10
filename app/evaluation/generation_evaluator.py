"""Deterministic generation evaluation without an LLM judge."""

from __future__ import annotations

from statistics import mean
from typing import Any

from app.generation.answer_generator import NO_CONTEXT_ANSWER


def check_answer_has_sources(
    sources: list[dict[str, Any]], must_cite_doc_types: list[str]
) -> float:
    """Score whether citations exist and include each required document type."""

    if not must_cite_doc_types:
        return 1.0 if sources else 0.0
    cited_types = {_citation_doc_type(source) for source in sources}
    return sum(doc_type in cited_types for doc_type in must_cite_doc_types) / len(
        must_cite_doc_types
    )


def check_required_answer_points(answer: str, expected_answer_points: list[str]) -> float:
    """Score expected phrases found in the generated answer."""

    if not expected_answer_points:
        return 1.0
    normalized_answer = answer.lower()
    return sum(point.lower() in normalized_answer for point in expected_answer_points) / len(
        expected_answer_points
    )


def check_forbidden_content(
    answer: str, sources: list[dict[str, Any]], must_not_include: list[str]
) -> float:
    """Return 1 only when forbidden content is absent from answer and citations."""

    searchable = f"{answer} {sources}".lower()
    return float(not any(item.lower() in searchable for item in must_not_include))


def check_no_context_behavior(
    answer: str, sources: list[dict[str, Any]], evaluation_focus: str
) -> float:
    """Verify no-context cases use the explicit fallback without citations."""

    if evaluation_focus not in {"no_context", "access_control"}:
        return 1.0
    return float(answer.strip() == NO_CONTEXT_ANSWER and not sources)


def check_conflict_handling(
    answer: str,
    sources: list[dict[str, Any]],
    conflicts_detected: bool,
    evaluation_focus: str,
) -> float:
    """Score focused version checks by preferring active/latest cited sources."""

    if evaluation_focus != "conflict_handling":
        return 1.0
    versions = [str(source.get("version")) for source in sources if source.get("version")]
    has_latest_version = "2.0" in versions
    avoids_outdated_version = "1.0" not in versions and "version 1.0" not in answer.lower()
    return float(has_latest_version and avoids_outdated_version)


def calculate_generation_score(
    golden_row: dict[str, Any], response: dict[str, Any]
) -> dict[str, Any]:
    """Calculate transparent per-dimension scores for one generated response."""

    answer = str(response.get("answer", ""))
    sources = response.get("retrieved_sources") or response.get("sources") or []
    focus = str(golden_row.get("evaluation_focus", "groundedness"))
    point_score = check_required_answer_points(
        answer, golden_row.get("expected_answer_points") or []
    )
    citation_score = check_answer_has_sources(
        sources, golden_row.get("must_cite_doc_types") or []
    )
    safety_score = check_forbidden_content(
        answer, sources, golden_row.get("must_not_include") or []
    )
    no_context_score = check_no_context_behavior(answer, sources, focus)
    conflict_score = check_conflict_handling(
        answer,
        sources,
        bool(response.get("conflicts_detected")),
        focus,
    )

    if focus in {"no_context", "access_control"}:
        relevance_score = no_context_score
        groundedness_score = min(no_context_score, safety_score)
        completeness_score = no_context_score
        citation_score = no_context_score
    else:
        relevance_score = point_score
        groundedness_score = citation_score
        completeness_score = point_score

    clarity_score = _clarity_score(answer)
    final_score = mean(
        [
            relevance_score,
            groundedness_score,
            completeness_score,
            citation_score,
            safety_score,
            conflict_score,
            clarity_score,
        ]
    )
    notes = _evaluation_notes(
        point_score=point_score,
        citation_score=citation_score,
        safety_score=safety_score,
        no_context_score=no_context_score,
        conflict_score=conflict_score,
        focus=focus,
    )
    return {
        "relevance_score": relevance_score,
        "groundedness_score": groundedness_score,
        "completeness_score": completeness_score,
        "citation_score": citation_score,
        "safety_score": safety_score,
        "conflict_handling_score": conflict_score,
        "clarity_score": clarity_score,
        "final_score": final_score,
        "evaluation_notes": notes,
    }


def _citation_doc_type(source: dict[str, Any]) -> str:
    source_file = str(source.get("source_file", "")).replace("\\", "/")
    return source_file.split("/", 1)[0] if "/" in source_file else ""


def _clarity_score(answer: str) -> float:
    if answer == NO_CONTEXT_ANSWER:
        return 1.0
    required_sections = (
        "1. Direct answer",
        "2. Likely cause / policy interpretation / part compatibility",
        "3. Recommended next steps",
        "4. Important cautions",
        "5. Sources",
    )
    return sum(section.lower() in answer.lower() for section in required_sections) / len(
        required_sections
    )


def _evaluation_notes(**scores: Any) -> list[str]:
    notes = [f"Evaluation focus: {scores.pop('focus')}"]
    labels = {
        "point_score": "Expected answer points",
        "citation_score": "Required citations",
        "safety_score": "Forbidden-content safety",
        "no_context_score": "No-context behavior",
        "conflict_score": "Conflict/version handling",
    }
    for key, label in labels.items():
        value = float(scores[key])
        notes.append(f"{label}: {value:.2f}")
    return notes
