"""Tests for the FastAPI query endpoint."""

from fastapi.testclient import TestClient

from api.main import QueryResponse, app


class FakeQueryService:
    def query(self, request):
        assert request.user_context.role == "technician"
        return QueryResponse(
            answer="Grounded answer",
            recommended_steps=["Check the sensor."],
            retrieved_sources=[{"chunk_id": "authorized-chunk"}],
            trace_id="trace-1",
            confidence="high",
            conflicts_detected=False,
        )


def test_query_endpoint_returns_structured_response() -> None:
    app.state.query_service = FakeQueryService()
    response = TestClient(app).post(
        "/query",
        json={
            "query": "My Vela is showing P0335.",
            "user_context": {
                "user_id": "u001",
                "role": "technician",
                "region": "US",
                "dealer_id": "DLR001",
            },
            "top_k": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Grounded answer"
    assert response.json()["retrieved_sources"] == [{"chunk_id": "authorized-chunk"}]
    assert response.json()["raw_retrieved_count"] == 0
    assert response.json()["role_filtered_count"] == 0
    assert response.json()["final_context_count"] == 0
