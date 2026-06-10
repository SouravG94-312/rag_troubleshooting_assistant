"""Structure-aware chunking strategies for loaded documents."""

import re
from dataclasses import dataclass
from typing import Any, Callable

from app.ingestion.document_loader import RawDocument


@dataclass(frozen=True)
class Chunk:
    """A retrieval-ready text chunk produced from a raw document."""

    chunk_id: str
    doc_id: str
    chunk_text: str
    chunk_type: str
    metadata: dict[str, Any]
    word_count: int


@dataclass(frozen=True)
class _Section:
    title: str
    heading_path: list[str]
    text: str


def chunk_document(
    document: RawDocument, max_words: int = 350, overlap_words: int = 50
) -> list[Chunk]:
    """Apply the appropriate chunking strategy for a document type."""
    strategies: dict[str, Callable[[RawDocument, int, int], list[Chunk]]] = {
        "fault_codes": fault_code_chunker,
        "troubleshooting": procedure_chunker,
        "warranty_policy": heading_based_chunker,
    }
    strategy = strategies.get(document.doc_type, fallback_chunker)
    return strategy(document, max_words, overlap_words)


def heading_based_chunker(
    document: RawDocument, max_words: int = 350, overlap_words: int = 50
) -> list[Chunk]:
    """Split Markdown by headings while retaining each section's heading path."""
    sections = _parse_markdown_sections(document.content)
    if not sections:
        return fallback_chunker(document, max_words, overlap_words)

    chunks: list[Chunk] = []
    for section in sections:
        section_text = _render_section(section)
        metadata = {
            "section_title": section.title,
            "heading_path": section.heading_path,
        }
        chunks.extend(
            _chunks_for_text(
                document,
                section_text,
                "heading",
                metadata,
                max_words,
                overlap_words,
            )
        )
    return _renumber_chunks(chunks)


def fault_code_chunker(
    document: RawDocument, max_words: int = 350, overlap_words: int = 50
) -> list[Chunk]:
    """Keep each fault-code section, including causes and resolutions, together."""
    section_starts = list(
        re.finditer(
            r"(?im)^(?:#{1,6}\s*)?(?:Fault Code:|Code:|FC-[A-Z0-9-]+).*$",
            document.content,
        )
    )

    # A single-code document is one semantic unit even when it has subheadings.
    if not section_starts:
        return _chunks_for_text(
            document,
            document.content,
            "fault_code",
            {
                "section_title": document.metadata.get("title", document.doc_id),
                "fault_code": document.metadata.get("fault_code"),
            },
            max_words,
            overlap_words,
        )

    chunks: list[Chunk] = []
    for index, start in enumerate(section_starts):
        end = section_starts[index + 1].start() if index + 1 < len(section_starts) else None
        section_text = document.content[start.start() : end].strip()
        section_title = start.group(0).lstrip("#").strip()
        chunks.extend(
            _chunks_for_text(
                document,
                section_text,
                "fault_code",
                {
                    "section_title": section_title,
                    "fault_code": _extract_fault_code(section_title),
                },
                max_words,
                overlap_words,
            )
        )
    return _renumber_chunks(chunks)


def procedure_chunker(
    document: RawDocument, max_words: int = 350, overlap_words: int = 50
) -> list[Chunk]:
    """Chunk procedures while keeping diagnostic and repair steps together."""
    sections = _parse_markdown_sections(document.content)
    if not sections:
        return fallback_chunker(document, max_words, overlap_words)

    groups: list[list[_Section]] = []
    index = 0
    while index < len(sections):
        section = sections[index]
        if (
            "diagnostic steps" in section.title.lower()
            and index + 1 < len(sections)
            and "repair steps" in sections[index + 1].title.lower()
        ):
            groups.append([section, sections[index + 1]])
            index += 2
        else:
            groups.append([section])
            index += 1

    # Pack complete structural groups when possible. Oversized groups are split
    # only after preserving their full numbered-step text as the split source.
    packed: list[list[_Section]] = []
    current: list[_Section] = []
    for group in groups:
        candidate = current + group
        candidate_text = "\n\n".join(_render_section(item) for item in candidate)
        if current and _word_count(candidate_text) > max_words:
            packed.append(current)
            current = list(group)
        else:
            current = candidate
    if current:
        packed.append(current)

    chunks: list[Chunk] = []
    for group in packed:
        text = "\n\n".join(_render_section(section) for section in group)
        titles = [section.title for section in group]
        heading_path = group[-1].heading_path if len(group) == 1 else titles
        chunks.extend(
            _chunks_for_text(
                document,
                text,
                "procedure",
                {"section_title": " + ".join(titles), "heading_path": heading_path},
                max_words,
                overlap_words,
            )
        )
    return _renumber_chunks(chunks)


def fallback_chunker(
    document: RawDocument, max_words: int = 350, overlap_words: int = 50
) -> list[Chunk]:
    """Split unstructured content by words with configurable overlap."""
    return _chunks_for_text(
        document, document.content, "fallback", {}, max_words, overlap_words
    )


def _parse_markdown_sections(content: str) -> list[_Section]:
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
    sections: list[_Section] = []
    heading_stack: list[str] = []
    current_title = ""
    current_path: list[str] = []
    current_lines: list[str] = []

    for line in content.splitlines():
        match = heading_pattern.match(line.strip())
        if match:
            if current_title:
                sections.append(
                    _Section(current_title, current_path, "\n".join(current_lines).strip())
                )
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            current_title = title
            current_path = list(heading_stack)
            current_lines = [line]
        elif current_title:
            current_lines.append(line)

    if current_title:
        sections.append(
            _Section(current_title, current_path, "\n".join(current_lines).strip())
        )
    return sections


def _render_section(section: _Section) -> str:
    """Prepend missing parent headings so a section remains understandable."""
    parent_headings = section.heading_path[:-1]
    prefix = "\n".join(
        f"{'#' * (level + 1)} {title}"
        for level, title in enumerate(parent_headings)
    )
    return "\n".join(part for part in (prefix, section.text) if part).strip()


def _chunks_for_text(
    document: RawDocument,
    text: str,
    chunk_type: str,
    metadata: dict[str, Any],
    max_words: int,
    overlap_words: int,
) -> list[Chunk]:
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be between zero and max_words - 1")

    words = text.split()
    if not words:
        return []

    step = max_words - overlap_words
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + max_words]
        if not chunk_words:
            break
        chunk_metadata = {
            **document.metadata,
            "source_file": document.source_file,
            **metadata,
        }
        chunks.append(
            Chunk(
                chunk_id="",
                doc_id=document.doc_id,
                chunk_text=" ".join(chunk_words),
                chunk_type=chunk_type,
                metadata=chunk_metadata,
                word_count=len(chunk_words),
            )
        )
        if start + max_words >= len(words):
            break
    return _renumber_chunks(chunks)


def _renumber_chunks(chunks: list[Chunk]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{chunk.doc_id}::chunk-{index:04d}",
            doc_id=chunk.doc_id,
            chunk_text=chunk.chunk_text,
            chunk_type=chunk.chunk_type,
            metadata=chunk.metadata,
            word_count=chunk.word_count,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def _extract_fault_code(text: str) -> str | None:
    match = re.search(r"\b(?:[PCBU]\d{4}|FC-[A-Z0-9-]+)\b", text, re.IGNORECASE)
    return match.group(0).upper() if match else None


def _word_count(text: str) -> int:
    return len(text.split())
