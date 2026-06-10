"""Generate grounded structured answers from selected context."""

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

from app.generation.citation_builder import build_citations
from app.retrieval import RetrievedChunk

NO_CONTEXT_ANSWER = (
    "No relevant authorized context was found in the indexed documents. "
    "Please verify ingestion, metadata filters, role access, or document coverage."
)


@dataclass(frozen=True)
class GeneratedAnswer:
    """Structured answer returned by an answer generator."""

    answer: str
    recommended_steps: list[str]
    sources: list[dict[str, Any]]
    confidence: str
    conflicts_detected: bool


class AnswerGenerator(Protocol):
    def generate(
        self,
        prompt: str,
        selected_chunks: list[RetrievedChunk],
        conflicts_detected: bool,
    ) -> GeneratedAnswer:
        """Generate a structured grounded answer."""


class OpenAIAnswerGenerator:
    """Generate structured JSON answers using the configured OpenAI model."""

    def __init__(self, api_key: str, model: str, max_retries: int = 3) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required unless mock mode is enabled.")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    def generate(
        self,
        prompt: str,
        selected_chunks: list[RetrievedChunk],
        conflicts_detected: bool,
    ) -> GeneratedAnswer:
        if not selected_chunks:
            return _no_context_answer(conflicts_detected)

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.responses.create(
                    model=self.model,
                    input=prompt,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "grounded_rag_answer",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": [
                                    "answer",
                                    "recommended_steps",
                                    "sources",
                                    "confidence",
                                    "conflicts_detected",
                                ],
                                "properties": {
                                    "answer": {"type": "string"},
                                    "recommended_steps": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "sources": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "required": [
                                                "chunk_id",
                                                "source_file",
                                                "title",
                                                "section_title",
                                                "version",
                                                "effective_date",
                                                "page",
                                            ],
                                            "properties": {
                                                key: {"type": ["string", "null"]}
                                                for key in (
                                                    "chunk_id",
                                                    "source_file",
                                                    "title",
                                                    "section_title",
                                                    "version",
                                                    "effective_date",
                                                    "page",
                                                )
                                            },
                                        },
                                    },
                                    "confidence": {
                                        "type": "string",
                                        "enum": ["high", "medium", "low"],
                                    },
                                    "conflicts_detected": {"type": "boolean"},
                                },
                            },
                        }
                    },
                )
                payload = json.loads(response.output_text)
                return _normalize_answer(payload, selected_chunks, conflicts_detected)
            except Exception as error:
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"OpenAI answer generation failed after {self.max_retries} attempts."
                    ) from error
                time.sleep(2 ** (attempt - 1))
        raise RuntimeError("OpenAI answer generation failed unexpectedly.")


class MockAnswerGenerator:
    """Create a deterministic grounded response for local end-to-end tests."""

    def generate(
        self,
        prompt: str,
        selected_chunks: list[RetrievedChunk],
        conflicts_detected: bool,
    ) -> GeneratedAnswer:
        if not selected_chunks:
            return _no_context_answer(conflicts_detected)

        excerpts = [chunk.document[:240].strip() for chunk in selected_chunks[:2]]
        answer = (
            "1. Direct answer\n"
            f"{excerpts[0]}\n\n"
            "2. Likely cause / policy interpretation / part compatibility\n"
            f"{excerpts[1] if len(excerpts) > 1 else excerpts[0]}\n\n"
            "3. Recommended next steps\nReview the cited source and follow its documented steps.\n\n"
            "4. Important cautions\nUse only authorized, active guidance and verify vehicle details.\n\n"
            "5. Sources\nSee the structured sources list."
        )
        return GeneratedAnswer(
            answer=answer,
            recommended_steps=["Review the cited source.", "Verify vehicle and policy details."],
            sources=build_citations(selected_chunks),
            confidence="high" if selected_chunks[0].final_score and selected_chunks[0].final_score >= 0.6 else "medium",
            conflicts_detected=conflicts_detected,
        )


def _normalize_answer(
    payload: dict[str, Any],
    selected_chunks: list[RetrievedChunk],
    conflicts_detected: bool,
) -> GeneratedAnswer:
    confidence = str(payload.get("confidence", "low")).lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    sources = payload.get("sources")
    return GeneratedAnswer(
        answer=str(payload.get("answer", "The answer is not available in the provided context.")),
        recommended_steps=[str(step) for step in payload.get("recommended_steps", [])],
        sources=sources if isinstance(sources, list) else build_citations(selected_chunks),
        confidence=confidence,
        conflicts_detected=bool(payload.get("conflicts_detected", conflicts_detected)),
    )


def _no_context_answer(conflicts_detected: bool) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer=NO_CONTEXT_ANSWER,
        recommended_steps=[],
        sources=[],
        confidence="low",
        conflicts_detected=conflicts_detected,
    )
