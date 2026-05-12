from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.data import TECHNICAL_PARAGRAPHS
from app.models import GenerativeModel, TextEmbeddingModel
from app.storage import VectorStore


Strategy = Literal["raw", "expanded"]


@dataclass(frozen=True)
class RetrievalResult:
    id: str
    text: str
    distance: float


class RetrievalEngine:
    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "technical_paragraphs",
        embedding_model: TextEmbeddingModel | None = None,
        generative_model: GenerativeModel | None = None,
    ) -> None:
        self.embedding_model = embedding_model or TextEmbeddingModel.from_pretrained(
            "textembedding-gecko@mock-local"
        )
        self.generative_model = generative_model or GenerativeModel()
        self.store = VectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )

    def ingest(self, documents: list[dict[str, str]] | None = None) -> int:
        docs = documents or TECHNICAL_PARAGRAPHS
        existing = self.store.existing_ids()
        pending = [doc for doc in docs if doc["id"] not in existing]
        if not pending:
            return 0

        embeddings = self._embed([doc["text"] for doc in pending])
        self.store.add(
            ids=[doc["id"] for doc in pending],
            documents=[doc["text"] for doc in pending],
            embeddings=embeddings,
            metadatas=[{"source": "technical_dataset"} for _ in pending],
        )
        return len(pending)

    def search(self, query: str, strategy: Strategy = "raw", top_k: int = 3) -> dict:
        search_query = query if strategy == "raw" else self.expand_query(query)
        results = self._query_store(search_query, top_k)
        return {
            "strategy": strategy,
            "input_query": query,
            "search_query": search_query,
            "results": [result.__dict__ for result in results],
        }

    def compare(self, query: str, top_k: int = 3) -> dict:
        return {
            "input_query": query,
            "strategy_a_raw_vector_search": self.search(query, "raw", top_k),
            "strategy_b_ai_enhanced_retrieval": self.search(query, "expanded", top_k),
        }

    def expand_query(self, query: str) -> str:
        prompt = (
            "Rewrite this user query for semantic vector retrieval. Add concise "
            "technical synonyms and related system terms.\n"
            f"Query: {query}"
        )
        return self.generative_model.generate_content(prompt).text

    def _query_store(self, query: str, top_k: int) -> list[RetrievalResult]:
        embedding = self._embed([query])[0]
        response = self.store.query(embedding, top_k)
        ids = response["ids"][0]
        documents = response["documents"][0]
        distances = response["distances"][0]
        return [
            RetrievalResult(id=doc_id, text=document, distance=round(distance, 4))
            for doc_id, document, distance in zip(ids, documents, distances)
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [embedding.values for embedding in self.embedding_model.get_embeddings(texts)]
