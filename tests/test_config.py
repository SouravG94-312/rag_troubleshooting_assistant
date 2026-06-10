"""Tests for environment-backed project configuration."""

from app.config import Settings


def test_settings_read_environment_from_any_working_directory(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embedding")

    settings = Settings.from_env()

    assert settings.embedding_model == "test-embedding"


def test_placeholder_api_keys_are_not_treated_as_configured() -> None:
    settings = Settings(
        openai_api_key="your-openai-api-key",
        chroma_db_path="./data/chroma",
        embedding_model="embedding",
        generation_model="generation",
    )

    assert settings.has_openai_api_key is False
