"""Build the initial broad Chroma metadata filter."""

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
    """Filter only by status; role and query metadata are applied in Python.

    Region is intentionally not required here because older/PoC chunks may not
    contain region metadata. Query signals remain available for reranking.
    """
    conditions: list[dict[str, Any]] = []
    if doc_status:
        conditions.append({"doc_status": {"$eq": doc_status}})
    if not conditions:
        return {}
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}
