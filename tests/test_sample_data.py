"""Checks for the small Phase 1 sample dataset."""

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
RAW_DATA = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "data" / "processed" / "document_metadata_schema.json"


def test_expected_sample_documents_exist() -> None:
    assert len(list((RAW_DATA / "troubleshooting").glob("*.md"))) == 2
    assert len(list((RAW_DATA / "warranty_policy").glob("*.md"))) == 2
    assert len(list((RAW_DATA / "fault_codes").glob("*.md"))) == 2
    assert len(list((RAW_DATA / "parts").glob("*.csv"))) == 1


def test_warranty_samples_cover_active_and_outdated_policies() -> None:
    policies = [
        path.read_text(encoding="utf-8")
        for path in (RAW_DATA / "warranty_policy").glob("*.md")
    ]

    assert any("doc_status: active" in policy for policy in policies)
    assert any("doc_status: outdated" in policy for policy in policies)


def test_parts_csv_has_required_columns_and_rows() -> None:
    csv_path = RAW_DATA / "parts" / "parts_catalog.csv"
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    assert reader.fieldnames == [
        "part_number",
        "part_name",
        "make",
        "model",
        "year",
        "system",
        "compatible_models",
    ]
    assert rows


def test_metadata_schema_contains_required_phase_one_fields() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    expected_fields = {
        "doc_id",
        "doc_type",
        "title",
        "make",
        "model",
        "year",
        "system",
        "part_number",
        "fault_code",
        "region",
        "version",
        "effective_date",
        "expiry_date",
        "doc_status",
        "access_roles",
        "source_file",
    }

    assert set(schema["properties"]) == expected_fields
