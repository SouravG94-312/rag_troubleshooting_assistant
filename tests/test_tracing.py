"""Tests for local JSON trace storage and trace API endpoints."""

from fastapi.testclient import TestClient

from api.main import app
from app.observability import TraceLogger


def test_trace_logger_writes_full_trace_and_recent_summary(tmp_path) -> None:
    logger = TraceLogger(tmp_path)
    trace = logger.start_trace(
        user_id="u001",
        user_role="technician",
        region="US",
        original_query="What does P0335 mean?",
    )
    logger.record(
        trace,
        query_analysis={"fault_code": "P0335"},
        raw_retrieved_count=2,
        role_filtered_count=1,
        role_filtered_chunks=[{"chunk_id": "chunk-1"}],
        selected_context_chunks=[{"chunk_id": "chunk-1"}],
        confidence="high",
        latency_ms=12.5,
    )

    trace_path = logger.save_trace(trace)

    assert trace_path.exists()
    assert logger.load_trace(trace.trace_id)["query_analysis"]["fault_code"] == "P0335"
    assert logger.load_trace(trace.trace_id)["role_filtered_chunks"][0]["chunk_id"] == "chunk-1"
    assert logger.recent_traces()[0]["trace_id"] == trace.trace_id
    assert logger.recent_traces()[0]["final_context_count"] == 1


def test_trace_endpoints_return_saved_trace_and_recent_summary(tmp_path) -> None:
    logger = TraceLogger(tmp_path)
    trace = logger.start_trace(
        user_id="u002",
        user_role="service_advisor",
        region="EU",
        original_query="Is this covered by warranty?",
    )
    logger.save_trace(trace)
    app.state.trace_logger = logger
    client = TestClient(app)

    trace_response = client.get(f"/trace/{trace.trace_id}")
    recent_response = client.get("/traces/recent")

    assert trace_response.status_code == 200
    assert trace_response.json()["trace_id"] == trace.trace_id
    assert recent_response.status_code == 200
    assert recent_response.json()[0]["trace_id"] == trace.trace_id


def test_trace_endpoint_returns_404_for_unknown_trace(tmp_path) -> None:
    app.state.trace_logger = TraceLogger(tmp_path)

    response = TestClient(app).get("/trace/not-a-trace-id")

    assert response.status_code == 404


def test_trace_logger_recreates_missing_trace_directory(tmp_path) -> None:
    traces_path = tmp_path / "traces"
    logger = TraceLogger(traces_path)
    traces_path.rmdir()
    trace = logger.start_trace(
        user_id="u003",
        user_role="technician",
        region="US",
        original_query="Verify trace directory recreation.",
    )

    trace_path = logger.save_trace(trace)

    assert trace_path.exists()
