"""Smoke tests for the Flask application."""

from app import create_app
from app.config import Settings


def test_health_endpoint() -> None:
    settings = Settings(
        openai_api_key="",
        chroma_db_path="./data/chroma",
        embedding_model="test-embedding-model",
        generation_model="test-generation-model",
    )
    client = create_app(settings).test_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"
