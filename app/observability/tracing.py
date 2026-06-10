"""Local JSON-based tracing for end-to-end RAG query executions."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class RAGTrace:
    """Serializable record of one RAG query execution."""

    trace_id: str
    timestamp: str
    user_id: str
    user_role: str
    region: str
    original_query: str
    query_analysis: dict[str, Any] = field(default_factory=dict)
    metadata_filter: dict[str, Any] = field(default_factory=dict)
    raw_retrieved_count: int = 0
    raw_retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    role_filtered_count: int = 0
    role_filtered_chunks: list[dict[str, Any]] = field(default_factory=list)
    reranked_chunks: list[dict[str, Any]] = field(default_factory=list)
    selected_context_chunks: list[dict[str, Any]] = field(default_factory=list)
    conflict_summary: str = ""
    final_prompt_preview: str = ""
    generated_answer: dict[str, Any] = field(default_factory=dict)
    retrieved_sources: list[dict[str, Any]] = field(default_factory=list)
    confidence: str = ""
    conflicts_detected: bool = False
    latency_ms: float = 0.0
    error_message: str | None = None


class TraceLogger:
    """Writes full traces and compact trace summaries to local JSON files."""

    def __init__(self, traces_path: str | Path) -> None:
        self.traces_path = Path(traces_path)
        self.traces_path.mkdir(parents=True, exist_ok=True)
        self.index_path = self.traces_path / "trace_index.jsonl"

    def start_trace(
        self,
        *,
        user_id: str,
        user_role: str,
        region: str,
        original_query: str,
    ) -> RAGTrace:
        return RAGTrace(
            trace_id=str(uuid.uuid4()),
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            user_role=user_role,
            region=region,
            original_query=original_query,
        )

    def record(self, trace: RAGTrace, **values: Any) -> None:
        """Record pipeline step values while rejecting unknown trace fields."""

        for name, value in values.items():
            if not hasattr(trace, name):
                raise AttributeError(f"Unknown RAGTrace field: {name}")
            setattr(trace, name, value)

    def save_trace(self, trace: RAGTrace) -> Path:
        self.traces_path.mkdir(parents=True, exist_ok=True)
        trace_path = self.traces_path / f"{trace.trace_id}.json"
        trace_path.write_text(
            json.dumps(asdict(trace), indent=2, ensure_ascii=True, default=str),
            encoding="utf-8",
        )
        with self.index_path.open("a", encoding="utf-8") as index_file:
            index_file.write(json.dumps(self._summary(trace), ensure_ascii=True) + "\n")
        return trace_path

    def load_trace(self, trace_id: str) -> dict[str, Any]:
        self._validate_trace_id(trace_id)
        trace_path = self.traces_path / f"{trace_id}.json"
        if not trace_path.exists():
            raise FileNotFoundError(f"Trace not found: {trace_id}")
        return json.loads(trace_path.read_text(encoding="utf-8"))

    def recent_traces(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []

        summaries: list[dict[str, Any]] = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                summaries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(summaries[-limit:]))

    @staticmethod
    def _validate_trace_id(trace_id: str) -> None:
        try:
            uuid.UUID(trace_id)
        except ValueError as error:
            raise FileNotFoundError(f"Trace not found: {trace_id}") from error

    @staticmethod
    def _summary(trace: RAGTrace) -> dict[str, Any]:
        return {
            "trace_id": trace.trace_id,
            "timestamp": trace.timestamp,
            "user_id": trace.user_id,
            "user_role": trace.user_role,
            "region": trace.region,
            "original_query": trace.original_query,
            "raw_retrieved_count": trace.raw_retrieved_count,
            "role_filtered_count": trace.role_filtered_count,
            "final_context_count": len(trace.selected_context_chunks),
            "confidence": trace.confidence,
            "conflicts_detected": trace.conflicts_detected,
            "latency_ms": trace.latency_ms,
            "error_message": trace.error_message,
        }
