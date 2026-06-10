"""FastAPI application for grounded automotive RAG queries."""

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings
from app.generation import (
    MockAnswerGenerator,
    OpenAIAnswerGenerator,
    build_citations,
    build_rag_prompt,
)
from app.ingestion import MockEmbedder, OpenAIEmbedder
from app.retrieval import ChromaRetriever, UserContext, resolve_conflicts

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class UserContextRequest(BaseModel):
    user_id: str
    role: str
    region: str
    dealer_id: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    user_context: UserContextRequest
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    recommended_steps: list[str]
    retrieved_sources: list[dict[str, Any]]
    trace_id: str
    confidence: str
    conflicts_detected: bool


class QueryService:
    """Coordinate retrieval, reranking, conflict handling, and generation."""

    def __init__(self, retriever: ChromaRetriever, answer_generator: Any) -> None:
        self.retriever = retriever
        self.answer_generator = answer_generator

    def query(self, request: QueryRequest) -> QueryResponse:
        user = UserContext(**request.user_context.model_dump())
        candidates = self.retriever.retrieve(
            request.query,
            user,
            top_k=max(request.top_k * 3, 20),
            rerank=True,
            include_outdated=True,
        )
        resolution = resolve_conflicts(candidates, user)
        selected = resolution.selected_context_chunks[: request.top_k]
        prompt = build_rag_prompt(
            request.query,
            selected,
            resolution.conflict_summary,
            user,
        )
        generated = self.answer_generator.generate(
            prompt,
            selected,
            bool(resolution.conflict_summary),
        )
        return QueryResponse(
            answer=generated.answer,
            recommended_steps=generated.recommended_steps,
            retrieved_sources=build_citations(selected),
            trace_id=str(uuid.uuid4()),
            confidence=generated.confidence,
            conflicts_detected=generated.conflicts_detected,
        )


def create_query_service(settings: Settings | None = None) -> QueryService:
    settings = settings or Settings.from_env()
    chroma_path = Path(settings.chroma_db_path)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path

    if settings.mock_mode:
        chroma_path = chroma_path.with_name(f"{chroma_path.name}_mock")
        return QueryService(ChromaRetriever(MockEmbedder(), chroma_path), MockAnswerGenerator())

    return QueryService(
        ChromaRetriever(
            OpenAIEmbedder(settings.openai_api_key, settings.embedding_model),
            chroma_path,
        ),
        OpenAIAnswerGenerator(settings.openai_api_key, settings.generation_model),
    )


app = FastAPI(title="Automotive RAG Troubleshooting Assistant", version="0.9.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "rag-troubleshooting-assistant", "status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    try:
        service = getattr(app.state, "query_service", None)
        if service is None:
            service = create_query_service()
            app.state.query_service = service
        return service.query(request)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
