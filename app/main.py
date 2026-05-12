from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.benchmark import BENCHMARK_QUERIES
from app.retrieval import RetrievalEngine


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    strategy: Literal["raw", "expanded"] = "raw"
    top_k: int = Field(default=3, ge=1, le=10)


app = FastAPI(title="Context-Aware Retrieval Engine")
engine = RetrievalEngine()


@app.on_event("startup")
def startup() -> None:
    engine.ingest()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest) -> dict:
    return engine.search(request.query, request.strategy, request.top_k)


@app.get("/benchmark")
def benchmark() -> dict:
    engine.ingest()
    return {
        "top_k": 3,
        "queries": BENCHMARK_QUERIES,
        "comparisons": [engine.compare(query, top_k=3) for query in BENCHMARK_QUERIES],
    }
