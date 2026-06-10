"""Load raw documents and print a human-readable summary."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import load_documents  # noqa: E402


def main() -> None:
    documents = load_documents(PROJECT_ROOT / "data" / "raw")

    print(f"Loaded {len(documents)} documents\n")
    for document in documents:
        print(f"doc_id: {document.doc_id}")
        print(f"doc_type: {document.doc_type}")
        print(f"source_file: {document.source_file}")
        print(f"title: {document.metadata.get('title', '(not available)')}")

        key_metadata = {
            key: value
            for key, value in document.metadata.items()
            if key != "title"
        }
        print(f"key_metadata: {key_metadata or '(none)'}")
        print("-" * 60)


if __name__ == "__main__":
    main()
