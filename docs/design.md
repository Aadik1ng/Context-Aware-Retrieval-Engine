# Design Notes

## 1. Similarity Metric: Cosine vs Euclidean Distance

### Why Cosine Similarity?

This pipeline uses **cosine similarity** (configured via `"hnsw:space": "cosine"` in ChromaDB). The choice is deliberate:

| Property | Cosine Similarity | Euclidean Distance |
|---|---|---|
| Measures | Angle between vectors | Absolute distance in space |
| Sensitive to magnitude? | No | Yes |
| Correct for normalized embeddings? | ✅ Yes | ⚠️ Equivalent only if norms are identical |
| Correct for semantic search? | ✅ Yes | ❌ Not generally |

**Text embeddings encode meaning in direction, not magnitude.** Two sentences that mean the same thing will point in the same direction in embedding space even if one is longer (and thus has a higher-magnitude raw embedding). Cosine similarity captures this; Euclidean distance does not.

`sentence-transformers` explicitly produces **L2-normalised** vectors (`normalize_embeddings=True`). For unit-norm vectors, L2 distance and cosine distance are monotonically related (`L2² = 2 − 2·cos(θ)`), so they rank identically — but cosine is the correct conceptual framing and matches the metric used by Vertex AI Vector Search, making the eventual migration frictionless.

**When would you use Euclidean?** Only when magnitude carries semantic meaning (e.g., audio amplitude vectors or spatial coordinate data). For NLP retrieval it is almost never the right choice.

---

## 2. Migrating to Vertex AI Vector Search (Matching Engine)

The local stack is intentionally structured to mirror the production Vertex AI API, making migration a one-component-at-a-time process.

### Component Swap Map

| Local component | Production Vertex AI equivalent |
|---|---|
| `TextEmbeddingModel` (hash fallback) | `vertexai.language_models.TextEmbeddingModel("text-embedding-004")` |
| `GenerativeModel` (keyword expansion) | `vertexai.generative_models.GenerativeModel("gemini-2.0-flash")` |
| ChromaDB `EphemeralClient` | Vertex AI Vector Search Index + IndexEndpoint |
| `VectorStore.add()` | Batch upsert via `IndexDatapoint` or streaming update |
| `VectorStore.query()` | `IndexEndpoint.find_neighbors()` |

### Step-by-Step Migration

#### Step 1 — Swap the Embedding Model

```python
# Before (local mock)
from app.models import TextEmbeddingModel
model = TextEmbeddingModel.from_pretrained("textembedding-gecko@mock-local")

# After (real Vertex AI)
import vertexai
from vertexai.language_models import TextEmbeddingModel
vertexai.init(project="my-project", location="us-central1")
model = TextEmbeddingModel.from_pretrained("text-embedding-004")
```

The `get_embeddings(texts)` call signature is identical — no other code changes needed.

#### Step 2 — Swap the Generative Model

```python
# Before (mock keyword expansion)
from app.models import GenerativeModel
gen = GenerativeModel()

# After (real Gemini)
from vertexai.generative_models import GenerativeModel
gen = GenerativeModel("gemini-2.0-flash")
```

`generate_content(prompt)` returns a response with a `.text` attribute in both the mock and the real SDK — the interface is already aligned.

#### Step 3 — Create a Vertex AI Vector Search Index

```bash
# Dimensions must match the embedding model output
# text-embedding-004 → 768 dimensions
gcloud ai indexes create \
  --display-name="retrieval-engine-index" \
  --metadata-schema-uri="gs://google-cloud-aiplatform/schema/matchingengine/metadata/nearest_neighbor_search_1.0.0.yaml" \
  --region=us-central1
```

Configure the index with:
- **Algorithm**: HNSW (mirrors the local ChromaDB HNSW config)
- **Distance measure**: `DOT_PRODUCT_DISTANCE` (equivalent to cosine on unit-norm vectors)
- **Dimensions**: 768

#### Step 4 — Swap `VectorStore` for the Matching Engine Client

```python
from google.cloud import aiplatform

aiplatform.init(project="my-project", location="us-central1")
endpoint = aiplatform.MatchingEngineIndexEndpoint("projects/.../indexEndpoints/...")

# Upsert (replaces VectorStore.add)
endpoint.upsert_datapoints(datapoints=[
    aiplatform.IndexDatapoint(
        datapoint_id=doc_id,
        feature_vector=embedding,
    )
    for doc_id, embedding in zip(ids, embeddings)
])

# Query (replaces VectorStore.query)
response = endpoint.find_neighbors(
    deployed_index_id="retrieval-engine-deployed",
    queries=[query_embedding],
    num_neighbors=top_k,
)
```

### Architecture Diagram

```
Local (current)                     Production (Vertex AI)
──────────────────────────────      ────────────────────────────────────
TextEmbeddingModel (hash)      →    TextEmbeddingModel ("text-embedding-004")
GenerativeModel (keywords)     →    GenerativeModel ("gemini-2.0-flash")
ChromaDB EphemeralClient       →    Vertex AI Vector Search Index
VectorStore (in-process)       →    MatchingEngineIndexEndpoint (managed)
FastAPI (local uvicorn)        →    Cloud Run / GKE (containerised)
```

### Estimated Effort

| Task | Effort |
|---|---|
| Swap embedding + generative models | < 1 hour |
| Create and deploy Vector Search index | 1–2 hours (index build time) |
| Rewrite `VectorStore` to use Matching Engine client | 2–4 hours |
| Update IAM / service account permissions | 1 hour |
| End-to-end integration testing | 2–4 hours |
