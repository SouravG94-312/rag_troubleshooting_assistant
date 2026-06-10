"""Tests for the Phase 2 raw document loader."""

from pathlib import Path

from app.ingestion import RawDocument, load_documents

RAW_DATA = Path(__file__).parents[1] / "data" / "raw"


def test_loads_markdown_documents_and_each_parts_csv_row() -> None:
    documents = load_documents(RAW_DATA)

    assert len(documents) == 11
    assert all(isinstance(document, RawDocument) for document in documents)
    assert {document.doc_type for document in documents} == {
        "troubleshooting",
        "warranty_policy",
        "fault_codes",
        "parts",
    }


def test_extracts_warranty_metadata() -> None:
    documents = load_documents(RAW_DATA)
    active_policy = next(
        document for document in documents if document.doc_id == "WP-NOV-US-PT-002"
    )

    assert active_policy.doc_type == "warranty_policy"
    assert active_policy.metadata["version"] == "2.0"
    assert active_policy.metadata["effective_date"] == "2023-01-01"
    assert active_policy.metadata["expiry_date"] == "2028-12-31"
    assert active_policy.metadata["region"] == "US"


def test_extracts_fault_code_and_parts_metadata() -> None:
    documents = load_documents(RAW_DATA)
    fault_code = next(
        document for document in documents if document.doc_id == "FC-NOV-P0335-001"
    )
    part = next(
        document
        for document in documents
        if document.metadata.get("part_number") == "NSM-CKP-2204"
        and document.doc_type == "parts"
    )

    assert fault_code.metadata["fault_code"] == "P0335"
    assert fault_code.metadata["model"] == "Vela"
    assert fault_code.metadata["part_number"] == "NSM-CKP-2204"
    assert part.metadata["title"] == "Crankshaft Position Sensor"
    assert part.source_file == "parts/parts_catalog.csv"


def test_ignores_unsupported_files(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw"
    troubleshooting_path = raw_path / "troubleshooting"
    troubleshooting_path.mkdir(parents=True)
    (troubleshooting_path / "example.txt").write_text(
        "# Example\n\n- doc_id: EXAMPLE-001\n- model: Vela",
        encoding="utf-8",
    )
    (troubleshooting_path / "ignored.pdf").write_text("not loaded", encoding="utf-8")

    documents = load_documents(raw_path)

    assert len(documents) == 1
    assert documents[0].doc_id == "EXAMPLE-001"
