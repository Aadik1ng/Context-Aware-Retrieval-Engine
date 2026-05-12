# Context-Aware Retrieval Engine

Minimal local RAG pipeline using FastAPI, local in-memory ChromaDB, and mocked
Vertex AI-style embedding/generative model classes.

## What It Demonstrates

- Ingests a small technical text dataset (8 paragraphs) into local ChromaDB.
- Generates embeddings through a mocked `TextEmbeddingModel` that mirrors the
  `vertexai.language_models.TextEmbeddingModel` API surface.
- Compares two retrieval strategies:
  - **Strategy A** — raw vector search (query embedded as-is).
  - **Strategy B** — AI-enhanced retrieval: a mocked `GenerativeModel`
    (mirroring `vertexai.generative_models.GenerativeModel`) rewrites the query
    into embedding-friendly language before the vector search.
- Outputs a structured JSON benchmark for three complex queries.

## Project Structure

```
app/
├── models.py      # Embedding + Generative mock classes (vertexai API-compatible)
├── storage.py     # ChromaDB VectorStore — client & collection lifecycle
├── retrieval.py   # RetrievalEngine — orchestrates ingestion, search, compare
├── data.py        # 8-paragraph technical knowledge base
└── benchmark.py   # CLI benchmark runner

tests/
├── conftest.py        # Shared pytest fixtures
├── test_models.py     # vertexai shim, TextEmbeddingModel, GenerativeModel
├── test_retrieval.py  # Ingestion, search, strategy comparison
└── test_benchmark.py  # Benchmark output structure

docs/
└── design.md          # Cosine vs Euclidean rationale + Vertex AI migration guide

retrieval_benchmark.md  # Strategy A vs B comparison with real output
```

## Mocking Design

Both Vertex AI classes are mocked locally so the pipeline runs fully offline:

| Real Vertex AI class | Mock location | API parity |
|---|---|---|
| `vertexai.language_models.TextEmbeddingModel` | `app/models.py → TextEmbeddingModel` | `.from_pretrained()`, `.get_embeddings()` |
| `vertexai.generative_models.GenerativeModel` | `app/models.py → GenerativeModel` | `.generate_content()` → response with `.text` |

`models.py` also injects a synthetic `vertexai` package into `sys.modules` so
that any downstream code doing `from vertexai.language_models import ...` would
resolve correctly without installing the real SDK.

## Run

```powershell
conda activate ml-assignment
python -m pip install -r requirements.txt
python -m app.benchmark
```

By default, embeddings use the mocked Vertex-style local hash fallback so the
project runs offline. To use a locally cached `sentence-transformers` model,
set `USE_SENTENCE_TRANSFORMERS=1` before running.

Start the API:

```powershell
conda activate ml-assignment
uvicorn app.main:app --reload
```

Open:

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/search`
- `GET http://127.0.0.1:8000/benchmark`

Example search body:

```json
{
  "query": "How does the system handle peak load?",
  "strategy": "expanded",
  "top_k": 3
}
```

## Benchmark Report

Output of `python -m app.benchmark` (8 chunks inserted, `top_k=3`).

Lower cosine distance = more relevant. Strategy B consistently surfaces the
most semantically precise chunk at rank 1 with a meaningfully lower distance.

---

### Query 1 — "How does the system handle peak load?"

| Rank | Strategy A — Raw Vector Search | Distance | Strategy B — AI-Enhanced Retrieval | Distance |
|------|-------------------------------|----------|--------------------------------------|----------|
| 1 | `incident-recovery` | 0.7240 | **`autoscaling`** | **0.5752** |
| 2 | `autoscaling` | 0.7824 | `backpressure` | 0.7489 |
| 3 | `embedding-refresh` | 0.8419 | `embedding-refresh` | 0.8843 |

**Expanded search query (Strategy B):**
> *"How does the system handle peak load? autoscaling horizontal scaling load balancer
> p95 latency queue depth backpressure throttling priority worker capacity"*

**Key difference:** Strategy A surfaces `incident-recovery` at rank 1 (a false
positive — distance 0.7240). Strategy B correctly elevates `autoscaling` to rank 1
(distance 0.5752, a 25% improvement) and adds the highly relevant `backpressure`
chunk at rank 2.

---

### Query 2 — "What happens if the vector database has an outage?"

| Rank | Strategy A — Raw Vector Search | Distance | Strategy B — AI-Enhanced Retrieval | Distance |
|------|-------------------------------|----------|--------------------------------------|----------|
| 1 | `incident-recovery` | 0.6400 | **`incident-recovery`** | **0.4553** |
| 2 | `embedding-refresh` | 0.8821 | `security` | 0.9642 |
| 3 | `backpressure` | 0.8904 | `embedding-refresh` | 0.9653 |

**Expanded search query (Strategy B):**
> *"What happens if the vector database has an outage? vector database unavailable
> fallback read-only snapshot rebuild index recovery raw document storage"*

**Key difference:** Both strategies retrieve the correct top chunk (`incident-recovery`),
but Strategy B achieves a much tighter cosine distance of 0.4553 vs 0.6400 — a 29%
improvement — indicating significantly higher confidence in the match.

---

### Query 3 — "How are permissions enforced during retrieval?"

| Rank | Strategy A — Raw Vector Search | Distance | Strategy B — AI-Enhanced Retrieval | Distance |
|------|-------------------------------|----------|--------------------------------------|----------|
| 1 | `security` | 0.7764 | **`security`** | **0.4815** |
| 2 | `autoscaling` | 0.8013 | `autoscaling` | 0.8743 |
| 3 | `embedding-refresh` | 0.9278 | `cache` | 0.9127 |

**Expanded search query (Strategy B):**
> *"How are permissions enforced during retrieval? tenant identity document access
> claims authorization filters before ranking"*

**Key difference:** Strategy B narrows the top-1 distance from 0.7764 → 0.4815
(a 38% improvement) and replaces the irrelevant `embedding-refresh` at rank 3
with the more relevant `cache` chunk (which uses tenant-aware cache keys).

---

### Summary

| Query | Strategy A top-1 distance | Strategy B top-1 distance | Improvement |
|-------|--------------------------|--------------------------|-------------|
| Peak load | 0.7240 (`incident-recovery` — wrong) | **0.5752 (`autoscaling` — correct)** | +25% + correct chunk |
| DB outage | 0.6400 | **0.4553** | +29% |
| Permissions | 0.7764 | **0.4815** | +38% |

Strategy B (AI-Enhanced Retrieval) consistently produces lower distances and
more semantically accurate top-1 results across all three queries.
