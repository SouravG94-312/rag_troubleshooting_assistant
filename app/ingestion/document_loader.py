"""Load raw automotive documents into a consistent in-memory model."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_SUFFIXES = {".txt", ".md", ".csv"}
SUPPORTED_DOC_TYPES = {"troubleshooting", "warranty_policy", "fault_codes", "parts"}
METADATA_FIELDS = {
    "title",
    "version",
    "effective_date",
    "expiry_date",
    "region",
    "fault_code",
    "model",
    "part_number",
    "doc_status",
    "access_roles",
    "make",
    "year",
    "system",
}


@dataclass(frozen=True)
class RawDocument:
    """A document loaded from the raw data directory."""

    doc_id: str
    doc_type: str
    source_file: str
    content: str
    metadata: dict[str, Any]


def load_documents(raw_data_path: str | Path) -> list[RawDocument]:
    """Load every supported document below a raw data directory."""
    raw_path = Path(raw_data_path)
    if not raw_path.is_dir():
        raise ValueError(f"Raw data directory does not exist: {raw_path}")

    documents: list[RawDocument] = []
    for source_path in sorted(raw_path.rglob("*")):
        if not source_path.is_file() or source_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        doc_type = _infer_doc_type(source_path, raw_path)
        if source_path.suffix.lower() == ".csv":
            documents.extend(_load_csv_documents(source_path, raw_path, doc_type))
        else:
            documents.append(_load_text_document(source_path, raw_path, doc_type))

    return documents


def _infer_doc_type(source_path: Path, raw_path: Path) -> str:
    """Infer document type from the first folder below data/raw."""
    relative_path = source_path.relative_to(raw_path)
    if len(relative_path.parts) < 2 or relative_path.parts[0] not in SUPPORTED_DOC_TYPES:
        raise ValueError(f"Unsupported document folder: {source_path}")
    return relative_path.parts[0]


def _load_text_document(source_path: Path, raw_path: Path, doc_type: str) -> RawDocument:
    content = source_path.read_text(encoding="utf-8")
    parsed_metadata = _parse_text_metadata(content)
    doc_id = parsed_metadata.pop("doc_id", _fallback_doc_id(doc_type, source_path.stem))
    metadata = _select_metadata(parsed_metadata)

    return RawDocument(
        doc_id=doc_id,
        doc_type=doc_type,
        source_file=source_path.relative_to(raw_path).as_posix(),
        content=content,
        metadata=metadata,
    )


def _load_csv_documents(
    source_path: Path, raw_path: Path, doc_type: str
) -> list[RawDocument]:
    documents: list[RawDocument] = []
    with source_path.open(encoding="utf-8", newline="") as csv_file:
        for row_number, row in enumerate(csv.DictReader(csv_file), start=1):
            cleaned_row = {key: value.strip() for key, value in row.items() if value}
            part_number = cleaned_row.get("part_number", "")
            title = cleaned_row.get("part_name", f"Parts catalog row {row_number}")
            metadata = _select_metadata({**cleaned_row, "title": title})
            content = "\n".join(f"{key}: {value}" for key, value in cleaned_row.items())

            documents.append(
                RawDocument(
                    doc_id=_fallback_doc_id(doc_type, part_number or str(row_number)),
                    doc_type=doc_type,
                    source_file=source_path.relative_to(raw_path).as_posix(),
                    content=content,
                    metadata=metadata,
                )
            )
    return documents


def _parse_text_metadata(content: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in content.splitlines():
        title_match = re.match(r"^#\s+(.+)$", line.strip())
        if title_match and "title" not in metadata:
            metadata["title"] = title_match.group(1).strip()

        metadata_match = re.match(r"^-\s+([a-z_]+):\s*(.+)$", line.strip())
        if metadata_match:
            key, value = metadata_match.groups()
            metadata[key] = value.strip()

    # Fault-code fixtures use applicable_model to describe model compatibility.
    if "model" not in metadata and "applicable_model" in metadata:
        metadata["model"] = metadata["applicable_model"]

    if "part_number" not in metadata:
        part_match = re.search(r"^-\s+([A-Z]{2,}-[A-Z0-9-]+)\s+-\s+", content, re.MULTILINE)
        if part_match:
            metadata["part_number"] = part_match.group(1)

    return metadata


def _select_metadata(metadata: dict[str, str]) -> dict[str, str]:
    """Return only metadata fields currently required by the loader contract."""
    return {key: value for key, value in metadata.items() if key in METADATA_FIELDS}


def _fallback_doc_id(doc_type: str, value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return f"{doc_type}-{normalized}"
