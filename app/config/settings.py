"""Environment-backed application settings."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Configuration values used by the application."""

    openai_api_key: str
    chroma_db_path: str
    embedding_model: str
    generation_model: str
    log_level: str = "INFO"
    mock_mode: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from the project-root .env file and environment."""
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            chroma_db_path=os.getenv("CHROMA_DB_PATH", "./data/chroma"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            generation_model=os.getenv("GENERATION_MODEL", "gpt-4.1-mini"),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            mock_mode=os.getenv("RAG_MOCK_MODE", "false").lower() in {"1", "true", "yes"},
        )

    @property
    def has_openai_api_key(self) -> bool:
        """Return whether a non-placeholder OpenAI API key is configured."""
        return bool(
            self.openai_api_key
            and self.openai_api_key.lower()
            not in {"your-openai-api-key", "replace-me", "changeme"}
        )
