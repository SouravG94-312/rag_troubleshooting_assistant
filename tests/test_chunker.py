"""Tests for structure-aware chunking."""

from app.ingestion import (
    RawDocument,
    fault_code_chunker,
    heading_based_chunker,
    procedure_chunker,
)


def make_document(content: str, doc_type: str = "warranty_policy") -> RawDocument:
    return RawDocument(
        doc_id="TEST-001",
        doc_type=doc_type,
        source_file=f"{doc_type}/test.md",
        content=content,
        metadata={"title": "Test Document"},
    )


def test_heading_chunker_preserves_heading_hierarchy() -> None:
    document = make_document(
        "# Warranty Guide\n\nIntro.\n\n## Eligibility\n\nEligible vehicles.\n\n"
        "### Required Evidence\n\nProvide the repair order."
    )

    chunks = heading_based_chunker(document)
    evidence_chunk = next(
        chunk for chunk in chunks if chunk.metadata["section_title"] == "Required Evidence"
    )

    assert evidence_chunk.metadata["heading_path"] == [
        "Warranty Guide",
        "Eligibility",
        "Required Evidence",
    ]
    assert "# Warranty Guide" in evidence_chunk.chunk_text
    assert "## Eligibility" in evidence_chunk.chunk_text
    assert "### Required Evidence" in evidence_chunk.chunk_text


def test_fault_code_chunker_keeps_cause_symptoms_and_resolution_together() -> None:
    document = make_document(
        "Fault Code: P0335\nCause: Failed sensor.\nSymptoms: No start.\n"
        "Resolution: Replace sensor.\n\n"
        "Fault Code: C0035\nCause: Damaged wire.\nSymptoms: ABS lamp.\n"
        "Resolution: Repair wire.",
        doc_type="fault_codes",
    )

    chunks = fault_code_chunker(document)

    assert len(chunks) == 2
    assert all("Cause:" in chunk.chunk_text for chunk in chunks)
    assert all("Symptoms:" in chunk.chunk_text for chunk in chunks)
    assert all("Resolution:" in chunk.chunk_text for chunk in chunks)
    assert chunks[0].metadata["fault_code"] == "P0335"
    assert chunks[1].metadata["fault_code"] == "C0035"


def test_procedure_chunker_keeps_diagnostic_and_repair_steps_together() -> None:
    document = make_document(
        "# No Start\n\n## Symptoms\n\nEngine cranks.\n\n"
        "## Diagnostic Steps\n\n1. Check battery.\n2. Check fuel.\n\n"
        "## Repair Steps\n\n1. Repair wiring.\n2. Replace relay.",
        doc_type="troubleshooting",
    )

    chunks = procedure_chunker(document, max_words=35, overlap_words=5)
    procedure_steps_chunk = next(
        chunk for chunk in chunks if "Diagnostic Steps" in chunk.chunk_text
    )

    assert "Repair Steps" in procedure_steps_chunk.chunk_text
    assert "2. Replace relay." in procedure_steps_chunk.chunk_text
