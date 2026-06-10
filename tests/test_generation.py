"""Tests for grounded prompt, citations, and mock answer generation."""

from app.generation import MockAnswerGenerator, OpenAIAnswerGenerator, build_citation, build_rag_prompt
from app.generation.answer_generator import NO_CONTEXT_ANSWER
from app.retrieval import RetrievedChunk, UserContext


def sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        "chunk-1",
        "Inspect the crankshaft position sensor connector.",
        {
            "source_file": "fault_codes/p0335.md",
            "title": "Fault Code P0335",
            "section_title": "Resolution Steps",
            "version": "2.0",
            "effective_date": "2023-01-01",
        },
        0.1,
        final_score=0.8,
    )


def test_prompt_contains_grounding_rules_context_and_conflicts() -> None:
    user = UserContext("u1", "technician", "US", "d1")
    prompt = build_rag_prompt("What should I check?", [sample_chunk()], ["old version rejected"], user)

    assert "Answer only from the provided authorized context" in prompt
    assert "Prefer the latest active documents" in prompt
    assert "old version rejected" in prompt
    assert "Inspect the crankshaft position sensor connector" in prompt
    assert "User role: technician" in prompt


def test_citation_and_mock_answer_are_structured() -> None:
    chunk = sample_chunk()
    citation = build_citation(chunk)
    answer = MockAnswerGenerator().generate("prompt", [chunk], True)

    assert citation["source_file"] == "fault_codes/p0335.md"
    assert citation["section_title"] == "Resolution Steps"
    assert answer.sources[0]["chunk_id"] == "chunk-1"
    assert answer.conflicts_detected is True
    assert answer.confidence == "high"


def test_no_context_uses_exact_grounded_fallback() -> None:
    answer = MockAnswerGenerator().generate("prompt", [], False)

    assert answer.answer == NO_CONTEXT_ANSWER
    assert answer.recommended_steps == []
    assert answer.sources == []
