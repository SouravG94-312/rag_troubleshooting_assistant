"""Load raw documents, chunk them, and write JSONL output."""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import chunk_document, load_documents, process_parts_tables  # noqa: E402

MAX_WORDS = 350
OVERLAP_WORDS = 50


def main() -> None:
    documents = load_documents(PROJECT_ROOT / "data" / "raw")
    text_chunks = [
        chunk
        for document in documents
        if document.doc_type != "parts"
        for chunk in chunk_document(document, MAX_WORDS, OVERLAP_WORDS)
    ]
    table_chunks = process_parts_tables(PROJECT_ROOT / "data" / "raw")
    chunks = text_chunks + table_chunks

    output_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(asdict(chunk)) + "\n")

    document_types = {document.doc_id: document.doc_type for document in documents}
    by_doc_type = Counter(
        chunk.metadata.get("doc_type", document_types.get(chunk.doc_id, "unknown"))
        for chunk in chunks
    )
    by_chunk_type = Counter(chunk.chunk_type for chunk in chunks)

    print(f"Saved {len(chunks)} chunks to {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Chunks by doc_type: {dict(sorted(by_doc_type.items()))}")
    print(f"Chunks by chunk_type: {dict(sorted(by_chunk_type.items()))}")


if __name__ == "__main__":
    main()
