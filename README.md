# Automotive RAG Troubleshooting Assistant

A small production-style Retrieval-Augmented Generation application for
automotive troubleshooting, fault codes, warranty policies, and parts data.

The project includes document loading, structure-aware chunking, CSV table
processing, OpenAI embeddings, ChromaDB storage, filtered retrieval, reranking,
conflict resolution, grounded answer generation, and a FastAPI endpoint.

## Project Structure

```text
rag_troubleshooting_assistant/
|-- app/
|   |-- config/
|   |-- ingestion/
|   |-- retrieval/
|   |-- generation/
|   |-- evaluation/
|   |-- observability/
|   `-- models/
|-- api/
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- eval/
|-- scripts/
|-- tests/
|-- requirements.txt
|-- .env.example
`-- README.md
```

## Setup

Run all commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Configuration is loaded from the project-root `.env` file, even if application
code changes the current working directory.

For real OpenAI embeddings and answer generation, set:

```dotenv
OPENAI_API_KEY=your-real-key
RAG_MOCK_MODE=false
```

Without an API key, the ingestion and retrieval test scripts automatically use
deterministic mock embeddings and `data/chroma_mock`.

## Build the Local Data Pipeline

Load and inspect source documents:

```powershell
python scripts/load_documents.py
```

Create structure-aware and table-aware chunks:

```powershell
python scripts/chunk_documents.py
```

Embed and upsert chunks into ChromaDB:

```powershell
python scripts/ingest_to_chroma.py
```

The collection name used by both ingestion and retrieval is
`automotive_rag_chunks`. Upserts make repeated ingestion safe.

Use `--mock` to explicitly force local deterministic embeddings:

```powershell
python scripts/ingest_to_chroma.py --mock
```

## Test Retrieval and Generation

```powershell
python scripts/test_query_analyzer.py
python scripts/test_retrieval.py
python scripts/test_reranking.py --mock
python scripts/test_end_to_end_query.py
```

Retrieval applies role, region, active document status, query metadata, and
intent filters. Optional query fields are omitted from the Chroma filter when
they are not detected.

Run the complete Phase 1-9 workflow without an API key:

```powershell
python scripts/smoke_test.py
```

## Run FastAPI

For real OpenAI mode:

```powershell
uvicorn api.main:app --reload
```

For local sample-data mode:

```powershell
$env:RAG_MOCK_MODE="true"
uvicorn api.main:app --reload
```

Available endpoints:

- `GET /health`
- `POST /query`
- Interactive documentation: `http://localhost:8000/docs`

Example request:

```json
{
  "query": "My Vela is showing P0335. What should I check?",
  "user_context": {
    "user_id": "u001",
    "role": "technician",
    "region": "US",
    "dealer_id": "DLR001"
  },
  "top_k": 5
}
```

The API returns a grounded answer, recommended steps, authorized citations,
trace ID, confidence, and conflict status. Unauthorized roles receive no
restricted source chunks.

## Run Tests

```powershell
python -m pytest
```

The tests use fake collections and mock providers where possible, so they do
not require an OpenAI API key.
