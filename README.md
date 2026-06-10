# Automotive RAG Troubleshooting Assistant

A small production-style Retrieval-Augmented Generation application for
automotive troubleshooting, fault codes, warranty policies, and parts data.

The project includes document loading, structure-aware chunking, CSV table
processing, OpenAI embeddings, ChromaDB storage, filtered retrieval, reranking,
conflict resolution, grounded answer generation, local JSON tracing, and a
FastAPI endpoint.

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

## Full Execution Order

Run every command from the project root in this order:

```powershell
python scripts/load_documents.py
python scripts/chunk_documents.py
python scripts/ingest_to_chroma.py --mock
python scripts/test_retrieval.py --mock
python scripts/test_end_to_end_query.py
python scripts/test_observability.py
python scripts/run_retrieval_evaluation.py --mock
python scripts/run_generation_evaluation.py --mock
python scripts/export_human_review_file.py
```

For one deterministic Phase 1-12 verification run:

```powershell
python scripts/run_full_smoke_test.py
```

The full smoke test labels each step, stops on failure, and reports the failed
step and exit code.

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

Retrieval applies active document status in Chroma, then enforces role access
in Python. Query metadata and intent signals are used during reranking.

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
- `GET /trace/{trace_id}`
- `GET /traces/recent`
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

## Observability

Every `/query` execution receives a unique trace ID. Full trace JSON files are
written to `data/processed/traces/{trace_id}.json`, and compact summaries are
appended to `data/processed/traces/trace_index.jsonl`.

Trace records include query analysis, filters, retrieved and reranked chunks,
selected context, conflict handling, a prompt preview, generated output,
latency, and errors. Empty-context queries are recorded as well.

Run a local mock query and inspect its saved trace:

```powershell
python scripts/test_observability.py
```

After starting FastAPI, inspect traces with:

```text
GET http://localhost:8000/trace/{trace_id}
GET http://localhost:8000/traces/recent
```

## Retrieval Evaluation

The golden retrieval dataset is stored at
`data/eval/retrieval_golden_dataset.jsonl`. It contains fault-code, warranty,
parts compatibility, and restricted-access queries with expected documents and
fallback keywords.

Run the retrieval-only evaluation:

```powershell
python scripts/run_retrieval_evaluation.py
```

Use `--mock` to explicitly evaluate the deterministic mock Chroma collection:

```powershell
python scripts/run_retrieval_evaluation.py --mock
```

Detailed per-query results are written to
`data/eval/retrieval_eval_results.jsonl`. Aggregate metrics for K=3, K=5, and
K=10 are written to `data/eval/retrieval_eval_summary.json`.

- **Hit Rate@K**: fraction of queries with at least one relevant result in the
  top K.
- **Precision@K**: fraction of the top K results that are relevant.
- **Recall@K**: fraction of expected relevant items found in the top K.
- **MRR@K**: rewards placing the first relevant result near the top.

To improve retrieval, inspect queries with low hit rate or recall for missing
coverage and metadata. Low precision suggests improving reranking or reducing
irrelevant candidates. Low MRR suggests the correct document is retrieved but
ranked too low. Restricted-access queries are expected to return no protected
chunks and may intentionally lower relevance metrics.

## Generation Evaluation And Human Review

Generation evaluation measures the quality and safety of the final answer,
while retrieval evaluation measures whether the correct chunks were found.
This phase uses deterministic checks and human review only. It does not use an
LLM as a judge.

Run the end-to-end generation evaluation:

```powershell
python scripts/run_generation_evaluation.py
```

Use deterministic mock generation explicitly:

```powershell
python scripts/run_generation_evaluation.py --mock
```

The runner writes:

- `data/eval/generation_eval_results.jsonl`: per-query answers, citations,
  trace IDs, deterministic scores, and notes.
- `data/eval/generation_eval_summary.json`: average relevance, groundedness,
  completeness, citation, safety, conflict-handling, clarity, and final scores.

The deterministic checks verify expected answer points, required source types,
forbidden content, latest-version handling, access safety, and no-context
fallback behavior. Use each result's `trace_id` to inspect retrieval and prompt
details when a score is unexpectedly low.

Create a fillable human-review CSV after running the evaluation:

```powershell
python scripts/export_human_review_file.py
```

Reviewers fill ratings from 1 to 5 and comments in
`data/eval/human_review_output.csv`. The blank column structure is also
available in `data/eval/human_review_template.csv`.

## Run Tests

```powershell
python -m pytest
```

The tests use fake collections and mock providers where possible, so they do
not require an OpenAI API key.
