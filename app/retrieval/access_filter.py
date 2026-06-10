"""Build Chroma-compatible metadata filters for authorized retrieval."""

import re
from dataclasses import dataclass
from typing import Any

from app.retrieval.query_analyzer import QuerySignals


@dataclass(frozen=True)
class UserContext:
    """Identity and access attributes supplied by the calling application."""

    user_id: str
    role: str
    region: str
    dealer_id: str


def build_access_filter(
    user_context: UserContext,
    signals: QuerySignals | None = None,
    doc_status: str | None = "active",
) -> dict[str, Any]:
    """Build a Chroma `where` filter from access context and query signals."""
    signals = signals or QuerySignals()
    allowed_regions = list(dict.fromkeys([user_context.region, "GLOBAL"]))
    conditions: list[dict[str, Any]] = [
        {_role_metadata_key(user_context.role): {"$eq": True}},
        {"region": {"$in": allowed_regions}},
    ]
    if doc_status:
        conditions.append({"doc_status": {"$eq": doc_status}})

    optional_filters = {
        "model": signals.model,
        "year": signals.year,
        "fault_code": signals.fault_code,
        "part_number": signals.part_number,
    }
    conditions.extend(
        {field: {"$eq": value}}
        for field, value in optional_filters.items()
        if value is not None
    )
    intent_chunk_types = {
        "troubleshooting": ["procedure"],
        "warranty": ["heading"],
        "fault_code": ["fault_code"],
        "parts_lookup": ["table_row", "table_summary"],
    }
    if signals.intent in intent_chunk_types:
        conditions.append(
            {"chunk_type": {"$in": intent_chunk_types[signals.intent]}}
        )
    return {"$and": conditions}


def _role_metadata_key(role: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")
    if not normalized:
        raise ValueError("User role must contain at least one letter or number.")
    return f"role_{normalized}"
