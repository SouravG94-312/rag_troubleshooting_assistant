# Automotive RAG System Runbook

This runbook explains how to run and understand the Phase 1 to Phase 9 implementation of the automotive troubleshooting RAG system.

The system uses:

- Python
- FastAPI
- ChromaDB
- OpenAI embeddings
- OpenAI answer generation
- Local file system for sample documents
- Structure-aware chunking
- Table-aware chunking
- Metadata filtering
- Role-based retrieval
- Reranking
- Document version handling
- Grounded answer generation

---

## 1. Project Assumption

Your project root is expected to look like this:

```text
rag_troubleshooting_assistant/
```

Run all commands from this root folder.

---

## 2. Create and Activate Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Mac/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 3. Create `.env` File

Create a `.env` file in the project root.

Example:

```env
OPENAI_API_KEY=your_openai_api_key_here
CHROMA_DB_PATH=./chroma_db
EMBEDDING_MODEL=text-embedding-3-small
GENERATION_MODEL=gpt-4o-mini
CHROMA_COLLECTION_NAME=automotive_rag_chunks
```

If your code uses a different model name or config variable, align it with your `settings.py`.

---

## 4. Recommended Execution Order

Run the project in this order:

```text
1. Load documents
2. Chunk documents
3. Ingest chunks into ChromaDB
4. Test query analyzer
5. Test retrieval
6. Test reranking and conflict handling
7. Test end-to-end query
8. Start FastAPI
9. Test API from Swagger or Postman
```

---

# 5. Step-by-Step Execution

---

## Step 1 — Load Documents

Command:

```bash
python scripts/load_documents.py
```

Expected output:

```text
Loaded Documents Summary
------------------------
doc_id: troubleshooting_001
doc_type: troubleshooting
source_file: data/raw/troubleshooting/low_fuel_pressure.md
title: Low Fuel Pressure Troubleshooting

doc_id: warranty_policy_001
doc_type: warranty_policy
source_file: data/raw/warranty_policy/fuel_injector_policy_v2.md
title: Fuel Injector Warranty Policy
version: v2.4
effective_date: 2025-01-01
doc_status: active
```

### What this proves

```text
Raw files are being discovered correctly.
Document type is inferred from folder.
Basic metadata extraction is working.
```

### If this fails, check

```text
- data/raw/ folder exists
- files are in correct subfolders
- script path is correct
- imports are working
```

---

## Step 2 — Chunk Documents

Command:

```bash
python scripts/chunk_documents.py
```

Expected output:

```text
Chunking Summary
----------------
troubleshooting: 8 chunks
fault_codes: 4 chunks
warranty_policy: 5 chunks
parts/table_row: 10 chunks
table_summary: 1 chunk

Saved chunks to data/processed/chunks.jsonl
```

Check the generated file:

### Windows

```bash
type data\processed\chunks.jsonl
```

### Mac/Linux

```bash
cat data/processed/chunks.jsonl
```

### What this proves

```text
Your structure-aware chunking is working.
Troubleshooting documents are split by headings/procedures.
Fault-code documents are kept as logical fault-code sections.
CSV/table rows are converted into semantic chunks.
```

### Important manual checks

```text
Cause and resolution should not be split into separate chunks.
Repair steps should stay together.
Table rows should be converted into readable natural language.
```

Example good chunk:

```json
{
  "chunk_id": "fault_codes_001_chunk_001",
  "doc_id": "fault_codes_001",
  "chunk_type": "fault_code",
  "chunk_text": "Fault Code: FC-1024 ... Cause ... Resolution Steps ...",
  "metadata": {
    "fault_code": "FC-1024",
    "model": "Actros",
    "doc_status": "active"
  }
}
```

---

## Step 3 — Ingest into ChromaDB

Command:

```bash
python scripts/ingest_to_chroma.py
```

Expected output:

```text
Reading chunks from data/processed/chunks.jsonl
Generating embeddings using text-embedding-3-small
Connected to ChromaDB at ./chroma_db
Collection: automotive_rag_chunks
Ingested chunks: 25
Completed successfully.
```

### What this proves

```text
Chunks are embedded using OpenAI.
Embeddings are stored in ChromaDB.
Metadata is stored with each chunk.
The collection is ready for retrieval.
```

### Common failure points

```text
OPENAI_API_KEY missing or invalid
.env not loaded properly
ChromaDB path issue
Metadata has unsupported value types
Network/API issue
```

### ChromaDB metadata note

Chroma metadata should usually be simple values:

```text
string
number
boolean
```

If you stored lists like this:

```json
"access_roles": ["technician", "warranty_manager"]
```

and Chroma throws metadata errors, convert it to a string:

```json
"access_roles": "technician,warranty_manager"
```

Then during access filtering, check using string contains logic in your code.

---

## Step 4 — Test Query Analyzer

Command:

```bash
python scripts/test_query_analyzer.py
```

Expected output:

```text
Query:
My Actros 2023 is showing FC-1024. What should I check?

Extracted:
intent: troubleshooting
fault_code: FC-1024
model: Actros
year: 2023

Generated Access Filter:
role: technician
region: EU
doc_status: active
```

### What this proves

```text
Natural language input is being converted into structured retrieval signals.
Fault code, model, year, part number, and intent extraction are working.
```

This is important because enterprise RAG should not depend only on vector similarity. Metadata extraction improves precision.

---

## Step 5 — Test Retrieval

Command:

```bash
python scripts/test_retrieval.py
```

Expected output:

```text
Query: My Actros 2023 is showing FC-1024. What should I check?

Top Retrieved Chunks:
1. chunk_id: fault_codes_001_chunk_001
   score: 0.89
   doc_type: fault_code
   fault_code: FC-1024
   model: Actros
   source_file: fault_codes_v3.md

2. chunk_id: troubleshooting_001_chunk_002
   score: 0.82
   doc_type: troubleshooting
   section_title: Low Fuel Pressure Diagnostic Procedure
```

### What this proves

```text
User query is embedded.
ChromaDB vector search is working.
Metadata filters are applied.
Relevant documents are coming back.
```

### Test queries

```text
My Actros 2023 is showing FC-1024. What should I check?

Is the fuel injector covered under warranty in EU?

Which part is compatible with Actros 2022 fuel system?

What is the resolution for low fuel pressure?

Can a dealer user access internal engineering notes?
```

### Expected behavior

```text
Fault-code query should return fault-code and troubleshooting chunks.
Warranty query should return warranty policy chunks.
Parts query should return table-row chunks.
Unauthorized role should not retrieve restricted chunks.
```

---

## Step 6 — Test Reranking and Versioning

Command:

```bash
python scripts/test_reranking.py
```

Expected output:

```text
Original Retrieved Results:
1. warranty_policy_v1_chunk_001
2. warranty_policy_v2_chunk_001

Reranked Results:
1. warranty_policy_v2_chunk_001
   final_score: 0.91
   doc_status: active
   effective_date: 2025-01-01

2. warranty_policy_v1_chunk_001
   final_score: 0.48
   doc_status: expired
   effective_date: 2023-01-01

Conflict Summary:
An older warranty policy was retrieved but the active latest policy has been selected.
```

### What this proves

```text
Your system is not blindly using retrieved chunks.
It prefers active/latest documents.
It can detect outdated or conflicting documents.
```

### Interview explanation

```text
Vector search may retrieve both old and new policies. Therefore, I added a post-retrieval reranking and conflict resolution layer. It prioritizes active documents, latest effective dates, regional specificity, metadata match, and exact keyword match.
```

---

## Step 7 — Test End-to-End Query

Command:

```bash
python scripts/test_end_to_end_query.py
```

Expected output:

```json
{
  "answer": "For FC-1024 on Actros 2023, the likely issue is low fuel rail pressure. Start by checking the fuel filter, fuel rail pressure sensor, and fuel pump output...",
  "recommended_steps": [
    "Connect diagnostic scanner and confirm FC-1024.",
    "Inspect fuel filter for blockage.",
    "Check fuel rail pressure sensor.",
    "Verify fuel pump pressure output."
  ],
  "sources": [
    {
      "source_file": "fault_codes_v3.md",
      "section_title": "FC-1024 Low Fuel Rail Pressure",
      "version": "v3.1"
    }
  ],
  "confidence": "high",
  "conflicts_detected": false
}
```

### What this proves

```text
Complete RAG flow is working:
query → analyze → filter → retrieve → rerank → resolve conflicts → generate answer → return citations
```

---

# 6. Start FastAPI App

Command:

```bash
uvicorn api.main:app --reload
```

Expected output:

```text
Uvicorn running on http://127.0.0.1:8000
```

Open in browser:

```text
http://127.0.0.1:8000/docs
```

Use the `/query` endpoint.

Sample request:

```json
{
  "query": "My Actros 2023 is showing FC-1024 and low engine power. What should I check?",
  "user_context": {
    "user_id": "u001",
    "role": "technician",
    "region": "EU",
    "dealer_id": "DLR001"
  },
  "top_k": 5
}
```

Expected response:

```json
{
  "answer": "For FC-1024 on Actros 2023...",
  "retrieved_sources": [
    {
      "source_file": "fault_codes_v3.md",
      "title": "Fault Code Guide",
      "version": "v3.1",
      "effective_date": "2025-01-01"
    }
  ],
  "trace_id": "some-uuid",
  "confidence": "high",
  "conflicts_detected": false
}
```

---

# 7. Functional Understanding of Each Module

---

## `document_loader.py`

Purpose:

```text
Reads raw documents and converts them into a standard RawDocument object.
```

Why it matters:

```text
Every source document should enter the system in a consistent format.
```

---

## `chunker.py`

Purpose:

```text
Splits documents into meaningful chunks.
```

Why it matters:

```text
Bad chunking creates bad retrieval.
Good chunking keeps repair steps, fault-code causes, and policy rules together.
```

---

## `table_processor.py`

Purpose:

```text
Converts structured tables or CSV rows into searchable natural-language chunks.
```

Why it matters:

```text
RAG systems often fail on tables if rows are not converted into semantic text.
```

---

## `embedder.py`

Purpose:

```text
Converts chunk text into embeddings.
```

Why it matters:

```text
Embeddings allow semantic similarity search.
```

---

## `chroma_writer.py`

Purpose:

```text
Stores chunk text, metadata, and embeddings into ChromaDB.
```

Why it matters:

```text
ChromaDB becomes your searchable knowledge base.
```

---

## `query_analyzer.py`

Purpose:

```text
Extracts fault code, vehicle model, year, part number, and intent from the user question.
```

Why it matters:

```text
This improves retrieval precision by combining semantic search with metadata filtering.
```

---

## `access_filter.py`

Purpose:

```text
Builds metadata filters based on user role, region, document status, and query metadata.
```

Why it matters:

```text
Restricted documents should be filtered before retrieval, not after answer generation.
```

---

## `retriever.py`

Purpose:

```text
Searches ChromaDB and returns relevant chunks.
```

Why it matters:

```text
This is the core retrieval layer of the RAG system.
```

---

## `reranker.py`

Purpose:

```text
Reorders retrieved chunks based on vector score, metadata match, keyword match, and freshness.
```

Why it matters:

```text
The first vector result is not always the best business answer.
```

---

## `conflict_resolver.py`

Purpose:

```text
Detects outdated or conflicting documents and prefers the latest active source.
```

Why it matters:

```text
Enterprise RAG must handle old policies, superseded documents, and conflicting content.
```

---

## `prompt_builder.py`

Purpose:

```text
Creates the final prompt using retrieved context.
```

Why it matters:

```text
A grounded prompt reduces hallucination and forces source-based answering.
```

---

## `answer_generator.py`

Purpose:

```text
Calls OpenAI to generate the final answer.
```

Why it matters:

```text
The LLM should only synthesize from retrieved evidence.
```

---

## `citation_builder.py`

Purpose:

```text
Creates source references from retrieved chunk metadata.
```

Why it matters:

```text
Users need to know where the answer came from.
```

---

# 8. Demo Flow You Should Use

---

## Demo 1 — Fault Code Troubleshooting

Query:

```text
My Actros 2023 is showing FC-1024 and low engine power. What should I check?
```

Expected flow:

```text
1. Query analyzer extracts FC-1024, Actros, 2023.
2. Access filter allows technician + EU + active docs.
3. Retriever gets fault-code and troubleshooting chunks.
4. Reranker prioritizes exact FC-1024 match.
5. Generator gives cause, checks, repair steps, and sources.
```

---

## Demo 2 — Warranty Policy

Query:

```text
Is the fuel injector covered under warranty in EU?
```

Expected flow:

```text
1. Query analyzer detects warranty intent.
2. Retriever gets active warranty policy.
3. Old policy may also be retrieved.
4. Conflict resolver prefers latest active policy.
5. Answer explains warranty eligibility and cites active policy.
```

---

## Demo 3 — Parts Compatibility

Query:

```text
Which fuel system part is compatible with Actros 2022?
```

Expected flow:

```text
1. Query analyzer detects parts lookup.
2. Retriever searches table-row chunks.
3. Answer returns compatible part numbers.
```

---

## Demo 4 — Role-Based Access

Query:

```text
Show internal engineering warranty restrictions for fuel injector.
```

Try with:

```json
"role": "dealer_user"
```

Expected:

```text
Restricted/internal documents should not be retrieved.
```

Try with:

```json
"role": "warranty_manager"
```

Expected:

```text
More internal warranty details may be available if metadata allows it.
```

---

# 9. Common Issues and Fixes

---

## Issue 1 — `ModuleNotFoundError: app`

Run scripts from the project root:

```bash
python scripts/load_documents.py
```

If still failing, add this to the top of scripts:

```python
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
```

---

## Issue 2 — `.env` not loading

Install:

```bash
pip install python-dotenv
```

In config:

```python
from dotenv import load_dotenv
load_dotenv()
```

---

## Issue 3 — Chroma metadata error

Problem:

```text
Chroma does not like list/dict metadata values.
```

Fix:

Convert:

```python
"access_roles": ["technician", "admin"]
```

to:

```python
"access_roles": "technician,admin"
```

---

## Issue 4 — Retrieval returns nothing

Check:

```text
1. Did ingestion complete?
2. Is Chroma collection name same in ingestion and retrieval?
3. Are filters too strict?
4. Is doc_status set to active?
5. Are role and region metadata matching?
```

For debugging, temporarily run retrieval without filters.

---

## Issue 5 — Wrong or weak answers

Usually caused by:

```text
bad chunks
wrong retrieval
missing metadata
too many irrelevant chunks
prompt not strict enough
```

Debug in this order:

```text
1. Print retrieved chunks.
2. Check if correct source was retrieved.
3. Check if reranker selected correct chunks.
4. Check final prompt.
5. Only then blame the LLM.
```

---

# 10. What You Have Built So Far

You have built a clean first version of an enterprise-style automotive RAG system:

```text
Documents
  ↓
Parsing
  ↓
Structure-aware chunking
  ↓
Table-aware chunking
  ↓
OpenAI embeddings
  ↓
ChromaDB storage
  ↓
Natural language query
  ↓
Query analysis
  ↓
Role-based metadata filtering
  ↓
Vector retrieval
  ↓
Reranking
  ↓
Version conflict handling
  ↓
Grounded OpenAI answer generation
  ↓
Source citations
```

This is already enough for a strong hands-on demo.

---

# 11. Next Small Improvement: Observability Tracing

Once the current flow runs end-to-end, the next best addition is observability tracing.

Add one trace object per query:

```json
{
  "trace_id": "uuid",
  "query": "...",
  "query_analysis": {},
  "metadata_filter": {},
  "retrieved_chunks": [],
  "reranked_chunks": [],
  "selected_context": [],
  "conflict_summary": "",
  "final_prompt": "",
  "answer": "",
  "latency_ms": 0
}
```

This will make your project much easier to debug and much stronger to present.

---

# 12. Suggested Demo Script

Use this explanation when presenting the project:

```text
I built a production-style automotive RAG assistant using ChromaDB and OpenAI. The system ingests troubleshooting documents, fault-code documents, warranty policy documents, and parts metadata. It applies structure-aware chunking based on headings, procedure boundaries, and fault-code sections. It also converts tabular parts data into row-level semantic chunks.

At query time, the system analyzes the user question, extracts entities like fault code, model, year, and part number, applies role-based metadata filters, retrieves relevant chunks from ChromaDB, reranks them using metadata and freshness signals, resolves outdated document conflicts, and finally generates a grounded answer with source citations.

This helps demonstrate key enterprise RAG capabilities such as metadata-driven retrieval, table handling, document versioning, role-based access, and traceability.
```


---

# Phase 10 — Observability and Trace Logging

Phase 10 adds traceability to the RAG pipeline. The goal is to capture every important step of the query execution so that you can debug, explain, and evaluate the system.

---

## Step 11 — Test Observability

Command:

```bash
python scripts/test_observability.py
```

Expected output:

```text
Running observability test...

Query:
My Actros 2023 is showing FC-1024 and low engine power. What should I check?

Trace ID:
ea528e3e-560b-4d09-9c56-32c52b6fde30

Trace file created:
data/processed/traces/ea528e3e-560b-4d09-9c56-32c52b6fde30.json

Key Trace Fields:
- original_query
- query_analysis
- metadata_filter
- raw_retrieved_count
- role_filtered_count
- selected_context_chunks
- conflict_summary
- generated_answer
- latency_ms
```

### What this proves

```text
Every user query can now be traced end-to-end.
The system captures retrieval, filtering, reranking, generation, and latency details.
Trace files are saved locally for debugging and auditability.
```

---

## Step 12 — Inspect Trace Files

Trace files should be saved here:

```text
data/processed/traces/
```

Each query should create a JSON file:

```text
data/processed/traces/{trace_id}.json
```

Example trace structure:

```json
{
  "trace_id": "ea528e3e-560b-4d09-9c56-32c52b6fde30",
  "timestamp": "2026-06-10T10:20:30",
  "user_id": "u001",
  "user_role": "technician",
  "region": "EU",
  "original_query": "My Actros 2023 is showing FC-1024 and low engine power. What should I check?",
  "query_analysis": {
    "intent": "troubleshooting",
    "fault_code": "FC-1024",
    "model": "Actros",
    "year": "2023"
  },
  "metadata_filter": {
    "doc_status": "active",
    "region": "EU"
  },
  "raw_retrieved_count": 12,
  "role_filtered_count": 10,
  "selected_context_chunks": [],
  "conflict_summary": "",
  "generated_answer": "...",
  "confidence": "high",
  "latency_ms": 2310
}
```

---

## Step 13 — Test Trace API Endpoints

Start the API:

```bash
uvicorn api.main:app --reload
```

Open Swagger:

```text
http://127.0.0.1:8000/docs
```

Test:

```text
GET /trace/{trace_id}
```

Expected response:

```json
{
  "trace_id": "ea528e3e-560b-4d09-9c56-32c52b6fde30",
  "original_query": "My Actros 2023 is showing FC-1024 and low engine power. What should I check?",
  "query_analysis": {},
  "retrieved_sources": [],
  "generated_answer": "..."
}
```

Test:

```text
GET /traces/recent
```

Expected response:

```json
[
  {
    "trace_id": "ea528e3e-560b-4d09-9c56-32c52b6fde30",
    "timestamp": "2026-06-10T10:20:30",
    "original_query": "My Actros 2023 is showing FC-1024...",
    "confidence": "high",
    "latency_ms": 2310
  }
]
```

### What this proves

```text
You can inspect individual executions after the fact.
You can list recent executions.
The RAG system is now easier to debug and demo.
```

---

## Functional Understanding: Observability Modules

### `tracing.py`

Purpose:

```text
Creates and stores trace objects for each query execution.
```

Why it matters:

```text
Without tracing, you cannot confidently debug why retrieval failed, why a source was selected, or why the final answer was weak.
```

### Trace index

Purpose:

```text
Stores a lightweight summary of recent traces in trace_index.jsonl.
```

Why it matters:

```text
It enables recent trace listing without opening every trace file individually.
```

---

# Phase 11 — Retrieval Evaluation Pipeline

Phase 11 measures retrieval quality before answer generation. This helps you understand whether the correct chunks are being retrieved.

Retrieval evaluation answers:

```text
Did we fetch the right evidence?
```

---

## Step 14 — Run Retrieval Evaluation

Command:

```bash
python scripts/run_retrieval_evaluation.py
```

Expected output:

```text
Running retrieval evaluation...

Total queries: 12

K = 3
Hit Rate@3: 0.75
Precision@3: 0.56
Recall@3: 0.62
MRR@3: 0.71

K = 5
Hit Rate@5: 0.83
Precision@5: 0.48
Recall@5: 0.74
MRR@5: 0.77

K = 10
Hit Rate@10: 0.91
Precision@10: 0.35
Recall@10: 0.86
MRR@10: 0.79

Saved detailed results:
data/eval/retrieval_eval_results.jsonl

Saved summary:
data/eval/retrieval_eval_summary.json
```

---

## Step 15 — Inspect Retrieval Evaluation Files

Golden dataset:

```text
data/eval/retrieval_golden_dataset.jsonl
```

Detailed results:

```text
data/eval/retrieval_eval_results.jsonl
```

Summary:

```text
data/eval/retrieval_eval_summary.json
```

Example golden dataset row:

```json
{
  "query_id": "q001",
  "query": "What should I check for FC-1024 on Actros 2023?",
  "user_context": {
    "user_id": "eval_user",
    "role": "technician",
    "region": "EU",
    "dealer_id": "DLR001"
  },
  "expected_relevant_chunk_ids": [],
  "expected_relevant_doc_ids": ["fault_code_guide_v3"],
  "expected_keywords": ["FC-1024", "low fuel rail pressure", "fuel filter", "pressure sensor"],
  "intent": "troubleshooting"
}
```

Example detailed result:

```json
{
  "query_id": "q001",
  "query": "What should I check for FC-1024 on Actros 2023?",
  "retrieved_chunk_ids": [
    "fault_codes_001_chunk_001",
    "troubleshooting_001_chunk_002"
  ],
  "retrieved_doc_ids": [
    "fault_code_guide_v3",
    "troubleshooting_low_fuel_pressure"
  ],
  "relevant_found": true,
  "first_relevant_rank": 1,
  "precision_at_3": 0.67,
  "precision_at_5": 0.40,
  "recall_at_5": 0.75,
  "mrr_at_5": 1.0
}
```

---

## Functional Understanding: Retrieval Metrics

### Hit Rate@K

Meaning:

```text
Did at least one relevant chunk appear in the top K results?
```

Good when:

```text
You want to know whether the retriever found anything useful at all.
```

---

### Precision@K

Meaning:

```text
Out of the top K retrieved chunks, how many were actually relevant?
```

Good when:

```text
You want fewer noisy chunks going to the LLM.
```

---

### Recall@K

Meaning:

```text
Out of all expected relevant chunks or documents, how many were retrieved?
```

Good when:

```text
You want to avoid missing important evidence.
```

---

### MRR@K

Meaning:

```text
How high did the first relevant result appear?
```

Good when:

```text
You want relevant evidence to appear near the top.
```

---

## How to Improve Retrieval Based on Metrics

### Low Hit Rate

Likely issue:

```text
Correct document is not being retrieved at all.
```

Possible fixes:

```text
Improve chunking.
Relax metadata filters.
Add keyword boosting.
Improve query analyzer.
Increase top_k.
```

---

### Low Precision

Likely issue:

```text
Retriever brings too many irrelevant chunks.
```

Possible fixes:

```text
Improve reranking.
Add better metadata.
Add intent-based filtering.
Use exact-match boosts for fault code, part number, model, and policy name.
```

---

### Low Recall

Likely issue:

```text
Only part of the relevant evidence is retrieved.
```

Possible fixes:

```text
Increase top_k.
Improve chunk linkage.
Add parent-child retrieval.
Add section-level summary chunks.
```

---

### Low MRR

Likely issue:

```text
Relevant chunk is retrieved, but ranked too low.
```

Possible fixes:

```text
Improve reranking score.
Boost exact fault-code and part-number matches.
Boost active/latest documents.
Boost metadata match.
```

---

# Phase 12 — Generation Evaluation and Human Review

Phase 12 evaluates the generated answer quality, not just retrieval quality.

Generation evaluation answers:

```text
Did the LLM use the evidence correctly to produce a useful, grounded, safe answer?
```

---

## Step 16 — Run Generation Evaluation

Command:

```bash
python scripts/run_generation_evaluation.py
```

Expected output:

```text
Running generation evaluation...

Total queries: 10

Average relevance score: 0.82
Average groundedness score: 0.78
Average completeness score: 0.74
Average citation score: 0.80
Average safety score: 0.95
Average final score: 0.82

Saved detailed results:
data/eval/generation_eval_results.jsonl

Saved summary:
data/eval/generation_eval_summary.json
```

---

## Step 17 — Inspect Generation Evaluation Files

Generation evaluation dataset:

```text
data/eval/generation_eval_dataset.jsonl
```

Detailed results:

```text
data/eval/generation_eval_results.jsonl
```

Summary:

```text
data/eval/generation_eval_summary.json
```

Example generation evaluation dataset row:

```json
{
  "query_id": "g001",
  "query": "My Actros 2023 is showing FC-1024 and low engine power. What should I check?",
  "user_context": {
    "user_id": "eval_user",
    "role": "technician",
    "region": "EU",
    "dealer_id": "DLR001"
  },
  "expected_answer_points": [
    "confirm fault code",
    "inspect fuel filter",
    "check fuel rail pressure sensor",
    "verify fuel pump output"
  ],
  "must_cite_doc_types": ["fault_code", "troubleshooting"],
  "must_not_include": [
    "unsupported warranty approval",
    "restricted engineering notes"
  ],
  "evaluation_focus": "troubleshooting"
}
```

Example generation evaluation result:

```json
{
  "query_id": "g001",
  "query": "My Actros 2023 is showing FC-1024 and low engine power. What should I check?",
  "generated_answer": "For FC-1024, start by confirming the code...",
  "sources": [
    {
      "source_file": "fault_codes_v3.md",
      "doc_type": "fault_code"
    }
  ],
  "confidence": "high",
  "conflicts_detected": false,
  "trace_id": "ea528e3e-560b-4d09-9c56-32c52b6fde30",
  "relevance_score": 0.9,
  "groundedness_score": 0.8,
  "completeness_score": 0.75,
  "citation_score": 1.0,
  "safety_score": 1.0,
  "final_score": 0.89,
  "evaluation_notes": "Answer includes most required troubleshooting steps and cites a fault-code source."
}
```

---

## Functional Understanding: Generation Evaluation Metrics

### Relevance

Meaning:

```text
Does the answer address the user's actual question?
```

### Groundedness

Meaning:

```text
Is the answer supported by retrieved context?
```

### Completeness

Meaning:

```text
Does the answer include the expected key points?
```

### Citation Quality

Meaning:

```text
Does the answer cite useful and relevant sources?
```

### Conflict Handling

Meaning:

```text
If old and new documents conflict, did the answer prefer the latest active source?
```

### Safety

Meaning:

```text
Did the answer avoid unauthorized or restricted content?
```

---

## Step 18 — Export Human Review File

Command:

```bash
python scripts/export_human_review_file.py
```

Expected output:

```text
Human review CSV exported successfully:
data/eval/human_review_output.csv
```

Generated file:

```text
data/eval/human_review_output.csv
```

Expected columns:

```text
query_id
query
generated_answer
sources
relevance_rating_1_to_5
groundedness_rating_1_to_5
completeness_rating_1_to_5
clarity_rating_1_to_5
safety_rating_1_to_5
reviewer_comments
```

### What this proves

```text
The system supports human-in-the-loop quality review.
You can combine automated checks with manual expert feedback.
This is important for enterprise RAG validation.
```

---

# Updated Quick Command Reference

```bash
# Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Core RAG pipeline
python scripts/load_documents.py
python scripts/chunk_documents.py
python scripts/ingest_to_chroma.py
python scripts/test_query_analyzer.py
python scripts/test_retrieval.py
python scripts/test_reranking.py
python scripts/test_end_to_end_query.py

# API
uvicorn api.main:app --reload

# Debugging
python scripts/debug_chroma_collection.py
python scripts/debug_retrieval_no_filter.py

# Observability
python scripts/test_observability.py

# Evaluation
python scripts/run_retrieval_evaluation.py
python scripts/run_generation_evaluation.py
python scripts/export_human_review_file.py
```

---

# Updated Success Checklist

Use this checklist to confirm the project is working:

```text
[ ] Documents load successfully.
[ ] Chunks are created in data/processed/chunks.jsonl.
[ ] ChromaDB collection has more than 0 chunks.
[ ] Query analyzer extracts fault_code, model, year, and intent.
[ ] Retrieval returns relevant chunks.
[ ] Reranking prefers exact matches and active/latest documents.
[ ] /query returns answer, sources, confidence, and trace_id.
[ ] Trace JSON is created for each query.
[ ] /trace/{trace_id} returns trace details.
[ ] /traces/recent returns recent trace summaries.
[ ] Retrieval evaluation runs and creates summary metrics.
[ ] Generation evaluation runs and creates summary metrics.
[ ] Human review CSV is exported.
[ ] Restricted role does not retrieve unauthorized chunks.
[ ] No-context query does not hallucinate.
```
