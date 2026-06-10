"""FastAPI application for grounded automotive RAG queries."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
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
from app.observability import TraceLogger
from app.retrieval import ChromaRetriever, UserContext, resolve_conflicts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACES_PATH = PROJECT_ROOT / "data" / "processed" / "traces"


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
    query_analysis: dict[str, Any] = Field(default_factory=dict)
    metadata_filter: dict[str, Any] = Field(default_factory=dict)
    raw_retrieved_count: int = 0
    role_filtered_count: int = 0
    final_context_count: int = 0


class QueryService:
    """Coordinate retrieval, reranking, conflict handling, and generation."""

    def __init__(
        self,
        retriever: ChromaRetriever,
        answer_generator: Any,
        trace_logger: TraceLogger | None = None,
    ) -> None:
        self.retriever = retriever
        self.answer_generator = answer_generator
        self.trace_logger = trace_logger or TraceLogger(DEFAULT_TRACES_PATH)

    def query(self, request: QueryRequest) -> QueryResponse:
        user = UserContext(**request.user_context.model_dump())
        trace = self.trace_logger.start_trace(
            user_id=user.user_id,
            user_role=user.role,
            region=user.region,
            original_query=request.query,
        )
        started_at = perf_counter()

        try:
            candidates = self.retriever.retrieve(
                request.query,
                user,
                top_k=request.top_k,
                rerank=True,
                include_outdated=False,
            )
            diagnostics = self.retriever.last_diagnostics
            self.trace_logger.record(
                trace,
                query_analysis=diagnostics.query_analysis,
                metadata_filter=diagnostics.metadata_filter,
                raw_retrieved_count=diagnostics.raw_retrieved_count,
                raw_retrieved_chunks=diagnostics.raw_retrieved_chunks,
                role_filtered_count=diagnostics.role_filtered_count,
                role_filtered_chunks=diagnostics.role_filtered_chunks,
                reranked_chunks=diagnostics.reranked_chunks,
            )

            resolution = resolve_conflicts(candidates, user)
            selected = resolution.selected_context_chunks[: request.top_k]
            self.trace_logger.record(
                trace,
                selected_context_chunks=[asdict(chunk) for chunk in selected],
                conflict_summary=resolution.conflict_summary,
            )

            prompt = build_rag_prompt(
                request.query,
                selected,
                resolution.conflict_summary,
                user,
            )
            self.trace_logger.record(trace, final_prompt_preview=prompt[:4000])

            generated = self.answer_generator.generate(
                prompt,
                selected,
                bool(resolution.conflict_summary),
            )
            citations = build_citations(selected)
            self.trace_logger.record(
                trace,
                generated_answer={
                    "answer": generated.answer,
                    "recommended_steps": generated.recommended_steps,
                    "sources": generated.sources,
                    "confidence": generated.confidence,
                    "conflicts_detected": generated.conflicts_detected,
                },
                retrieved_sources=citations,
                confidence=generated.confidence,
                conflicts_detected=generated.conflicts_detected,
            )

            return QueryResponse(
                answer=generated.answer,
                recommended_steps=generated.recommended_steps,
                retrieved_sources=citations,
                trace_id=trace.trace_id,
                confidence=generated.confidence,
                conflicts_detected=generated.conflicts_detected,
                query_analysis=diagnostics.query_analysis,
                metadata_filter=diagnostics.metadata_filter,
                raw_retrieved_count=diagnostics.raw_retrieved_count,
                role_filtered_count=diagnostics.role_filtered_count,
                final_context_count=len(selected),
            )
        except Exception as error:
            self.trace_logger.record(
                trace, error_message=f"{type(error).__name__}: {error}"
            )
            raise
        finally:
            self.trace_logger.record(
                trace, latency_ms=round((perf_counter() - started_at) * 1000, 2)
            )
            self.trace_logger.save_trace(trace)


def create_query_service(
    settings: Settings | None = None,
    trace_logger: TraceLogger | None = None,
) -> QueryService:
    settings = settings or Settings.from_env()
    chroma_path = Path(settings.chroma_db_path)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path

    if settings.mock_mode:
        chroma_path = chroma_path.with_name(f"{chroma_path.name}_mock")
        return QueryService(
            ChromaRetriever(MockEmbedder(), chroma_path),
            MockAnswerGenerator(),
            trace_logger,
        )

    return QueryService(
        ChromaRetriever(
            OpenAIEmbedder(settings.openai_api_key, settings.embedding_model),
            chroma_path,
        ),
        OpenAIAnswerGenerator(settings.openai_api_key, settings.generation_model),
        trace_logger,
    )


app = FastAPI(title="Automotive RAG Troubleshooting Assistant", version="0.10.0")


def get_trace_logger() -> TraceLogger:
    trace_logger = getattr(app.state, "trace_logger", None)
    if trace_logger is None:
        trace_logger = TraceLogger(DEFAULT_TRACES_PATH)
        app.state.trace_logger = trace_logger
    return trace_logger


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "rag-troubleshooting-assistant", "status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    try:
        service = getattr(app.state, "query_service", None)
        if service is None:
            service = create_query_service(trace_logger=get_trace_logger())
            app.state.query_service = service
        return service.query(request)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/trace/{trace_id}")
def get_trace(trace_id: str) -> dict[str, Any]:
    try:
        return get_trace_logger().load_trace(trace_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/traces/recent")
def get_recent_traces() -> list[dict[str, Any]]:
    return get_trace_logger().recent_traces(limit=10)
