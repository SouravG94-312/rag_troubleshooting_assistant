"""Convert CSV tables into semantic row and summary chunks."""

import csv
import re
from pathlib import Path

from app.ingestion.chunker import Chunk


def process_parts_csv(csv_path: str | Path, raw_data_path: str | Path) -> list[Chunk]:
    """Create one semantic chunk per parts row and one table summary chunk."""
    source_path = Path(csv_path)
    raw_path = Path(raw_data_path)

    with source_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = reader.fieldnames or []
        rows = [
            {key: value.strip() for key, value in row.items() if value}
            for row in reader
        ]

    source_file = source_path.relative_to(raw_path).as_posix()
    table_id = f"parts-table-{_slug(source_path.stem)}"
    chunks = [
        _create_row_chunk(row, source_file, table_id, index)
        for index, row in enumerate(rows, start=1)
    ]
    chunks.append(_create_summary_chunk(source_path.stem, source_file, table_id, columns, rows))
    return chunks


def process_parts_tables(raw_data_path: str | Path) -> list[Chunk]:
    """Process every CSV table in the raw parts directory."""
    raw_path = Path(raw_data_path)
    parts_path = raw_path / "parts"
    if not parts_path.is_dir():
        return []

    chunks: list[Chunk] = []
    for csv_path in sorted(parts_path.glob("*.csv")):
        chunks.extend(process_parts_csv(csv_path, raw_path))
    return chunks


def _create_row_chunk(
    row: dict[str, str], source_file: str, table_id: str, row_number: int
) -> Chunk:
    part_number = row.get("part_number", f"row-{row_number}")
    part_name = row.get("part_name", "automotive part")
    make = row.get("make", "unknown make")
    model = row.get("model", "unknown model")
    year = row.get("year", "unknown year")
    system = row.get("system", "unspecified system")
    compatible_models = row.get("compatible_models", "unspecified models")
    text = (
        f"Part {part_number} is a {part_name} for {make} {model} {year}. "
        f"It belongs to the {system} system and is compatible with "
        f"{compatible_models}."
    )
    metadata = {
        "doc_type": "parts",
        "chunk_type": "table_row",
        "part_number": part_number,
        "make": make,
        "model": model,
        "year": year,
        "system": system,
        "source_file": source_file,
        "table_name": table_id,
        "row_number": row_number,
        "access_roles": ["technician", "service_advisor"],
        "doc_status": "active",
        "region": "GLOBAL",
    }
    return Chunk(
        chunk_id=f"{table_id}::row-{row_number:04d}",
        doc_id=f"parts-{_slug(part_number)}",
        chunk_text=text,
        chunk_type="table_row",
        metadata=metadata,
        word_count=len(text.split()),
    )


def _create_summary_chunk(
    table_name: str,
    source_file: str,
    table_id: str,
    columns: list[str],
    rows: list[dict[str, str]],
) -> Chunk:
    makes = sorted({row["make"] for row in rows if row.get("make")})
    systems = sorted({row["system"] for row in rows if row.get("system")})
    text = (
        f"Table {table_name} is an automotive parts catalog with {len(rows)} rows. "
        f"Its columns are {', '.join(columns)}. It describes parts, vehicle "
        f"compatibility, and systems for {', '.join(makes) or 'multiple makes'} "
        f"across {', '.join(systems) or 'multiple systems'}."
    )
    metadata = {
        "doc_type": "parts",
        "chunk_type": "table_summary",
        "source_file": source_file,
        "table_name": table_name,
        "row_count": len(rows),
        "columns": columns,
        "access_roles": ["technician", "service_advisor"],
        "doc_status": "active",
        "region": "GLOBAL",
    }
    return Chunk(
        chunk_id=f"{table_id}::summary",
        doc_id=table_id,
        chunk_text=text,
        chunk_type="table_summary",
        metadata=metadata,
        word_count=len(text.split()),
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


# TODO: Add PDF table extraction adapters using pdfplumber or Camelot in a
# future phase. This module intentionally supports CSV only for now.
