"""Resolve conflicting policy, fault-code, and parts chunks."""

from dataclasses import dataclass
from datetime import date

from app.retrieval.access_filter import UserContext
from app.retrieval.retriever import RetrievedChunk


@dataclass(frozen=True)
class ConflictResolution:
    """Selected context and chunks rejected as outdated or conflicting."""

    selected_context_chunks: list[RetrievedChunk]
    outdated_or_conflicting_chunks: list[RetrievedChunk]
    conflict_summary: list[str]


def resolve_conflicts(
    chunks: list[RetrievedChunk], user_context: UserContext
) -> ConflictResolution:
    """Select the preferred chunk from each detected conflict group."""
    grouped: dict[str, list[RetrievedChunk]] = {}
    ungrouped: list[RetrievedChunk] = []
    for chunk in chunks:
        key = _conflict_key(chunk)
        if key:
            grouped.setdefault(key, []).append(chunk)
        else:
            ungrouped.append(chunk)

    selected = list(ungrouped)
    rejected: list[RetrievedChunk] = []
    summaries: list[str] = []
    for key, group in grouped.items():
        ordered = sorted(
            group,
            key=lambda chunk: _preference_key(chunk, user_context),
            reverse=True,
        )
        selected.append(ordered[0])
        if len(ordered) > 1 and _has_version_conflict(ordered):
            rejected.extend(ordered[1:])
            summaries.append(
                f"{key}: selected {ordered[0].chunk_id}; rejected "
                f"{', '.join(chunk.chunk_id for chunk in ordered[1:])}."
            )
        else:
            selected.extend(ordered[1:])

    selected.sort(key=lambda chunk: chunk.final_score or 0.0, reverse=True)
    return ConflictResolution(selected, rejected, summaries)


def _conflict_key(chunk: RetrievedChunk) -> str | None:
    metadata = chunk.metadata
    if metadata.get("fault_code"):
        return f"fault_code:{metadata['fault_code']}"
    if metadata.get("part_number"):
        return f"part:{metadata['part_number']}"
    if metadata.get("version") or metadata.get("effective_date"):
        title = metadata.get("title")
        section = metadata.get("section_title", "")
        if title:
            return f"policy:{title}:{section}"
    return None


def _has_version_conflict(chunks: list[RetrievedChunk]) -> bool:
    versions = {
        (chunk.metadata.get("version"), chunk.metadata.get("effective_date"))
        for chunk in chunks
    }
    return len(versions) > 1


def _preference_key(chunk: RetrievedChunk, user_context: UserContext) -> tuple:
    metadata = chunk.metadata
    active = int(metadata.get("doc_status") == "active")
    effective = _date_ordinal(metadata.get("effective_date"))
    region_specific = int(metadata.get("region") == user_context.region)
    source_priority = float(metadata.get("source_priority", 0))
    score = chunk.final_score or 0.0
    return active, effective, region_specific, source_priority, score


def _date_ordinal(value: object) -> int:
    try:
        return date.fromisoformat(str(value)).toordinal()
    except ValueError:
        return 0
