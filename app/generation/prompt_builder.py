"""Build grounded prompts for automotive RAG answer generation."""

import json

from app.generation.citation_builder import build_citation
from app.retrieval import RetrievedChunk, UserContext


def build_rag_prompt(
    question: str,
    selected_chunks: list[RetrievedChunk],
    conflict_summary: list[str],
    user_context: UserContext,
) -> str:
    """Build a prompt containing authorized context and response instructions."""
    context_blocks = []
    for index, chunk in enumerate(selected_chunks, start=1):
        context_blocks.append(
            f"[Context {index}]\n"
            f"Citation: {json.dumps(build_citation(chunk), sort_keys=True)}\n"
            f"Content: {chunk.document}"
        )

    conflicts = "\n".join(f"- {item}" for item in conflict_summary) or "- None detected"
    context = "\n\n".join(context_blocks) or "No authorized context was retrieved."
    return f"""You are an automotive troubleshooting RAG assistant.

Answer only from the provided authorized context. If the answer is not
available in the context, clearly say so. Prefer the latest active documents.
Mention outdated or conflicting documents only when relevant. Do not reveal or
infer restricted documents.

User role: {user_context.role}
User region: {user_context.region}
Question: {question}

Conflict summary:
{conflicts}

Authorized context:
{context}

Return valid JSON with exactly these keys:
- answer: a string using this structure:
  1. Direct answer
  2. Likely cause / policy interpretation / part compatibility
  3. Recommended next steps
  4. Important cautions
  5. Sources
- recommended_steps: an array of strings
- sources: an array of citation objects
- confidence: one of high, medium, low
- conflicts_detected: a boolean
"""
