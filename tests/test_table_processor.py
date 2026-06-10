"""Tests for CSV table-aware processing."""

from pathlib import Path

from app.ingestion import process_parts_csv, process_parts_tables

RAW_DATA = Path(__file__).parents[1] / "data" / "raw"
PARTS_CSV = RAW_DATA / "parts" / "parts_catalog.csv"


def test_parts_csv_creates_semantic_row_chunks_and_summary() -> None:
    chunks = process_parts_csv(PARTS_CSV, RAW_DATA)
    row_chunks = [chunk for chunk in chunks if chunk.chunk_type == "table_row"]
    summary_chunks = [chunk for chunk in chunks if chunk.chunk_type == "table_summary"]

    assert len(row_chunks) == 5
    assert len(summary_chunks) == 1
    assert "Part NSM-FPR-2210 is a Fuel Pump Relay" in row_chunks[0].chunk_text
    assert "compatible with Vela 2020-2024; Astra 2021-2023" in row_chunks[0].chunk_text
    assert "5 rows" in summary_chunks[0].chunk_text
    assert summary_chunks[0].metadata["columns"] == [
        "part_number",
        "part_name",
        "make",
        "model",
        "year",
        "system",
        "compatible_models",
    ]


def test_row_chunks_contain_required_parts_metadata() -> None:
    row_chunk = next(
        chunk
        for chunk in process_parts_tables(RAW_DATA)
        if chunk.chunk_type == "table_row"
    )

    assert row_chunk.metadata["doc_type"] == "parts"
    assert row_chunk.metadata["chunk_type"] == "table_row"
    assert row_chunk.metadata["part_number"] == "NSM-FPR-2210"
    assert row_chunk.metadata["make"] == "Northstar Motors"
    assert row_chunk.metadata["model"] == "Vela"
    assert row_chunk.metadata["year"] == "2022"
    assert row_chunk.metadata["system"] == "engine"
