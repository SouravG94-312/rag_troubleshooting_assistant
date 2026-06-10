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
