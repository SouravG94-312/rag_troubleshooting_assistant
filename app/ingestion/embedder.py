"""Embedding providers used during ChromaDB ingestion."""

import hashlib
import math
import time
from typing import Protocol


class Embedder(Protocol):
    """Small interface shared by real and mock embedding providers."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector for each input text."""


class OpenAIEmbedder:
    """Generate embeddings with OpenAI and retry transient failures."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int = 3,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required unless --mock is used.")

        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError(
                "The openai package is not installed. Run: pip install -r requirements.txt"
            ) from error

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, retrying failures with simple exponential backoff."""
        if not texts:
            return []

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.embeddings.create(model=self.model, input=texts)
                ordered_data = sorted(response.data, key=lambda item: item.index)
                return [item.embedding for item in ordered_data]
            except Exception as error:
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"OpenAI embedding failed after {self.max_retries} attempts."
                    ) from error
                time.sleep(self.retry_delay_seconds * (2 ** (attempt - 1)))

        raise RuntimeError("OpenAI embedding failed unexpectedly.")


class MockEmbedder:
    """Generate deterministic local embeddings for pipeline tests."""

    def __init__(self, dimensions: int = 16) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    def _embed_text(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [
            (digest[index % len(digest)] / 255.0) * 2.0 - 1.0
            for index in range(self.dimensions)
        ]
        magnitude = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / magnitude for value in values]
