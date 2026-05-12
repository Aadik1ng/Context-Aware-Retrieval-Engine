from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings


class VectorStore:
    """Manages ChromaDB client and collection lifecycle.

    Responsible solely for persistence and raw vector add/query
    operations.  Embedding generation and query-expansion logic live
    in :class:`app.retrieval.RetrievalEngine`.
    """

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "technical_paragraphs",
    ) -> None:
        logging.getLogger("chromadb.telemetry.product.posthog").disabled = True
        settings = Settings(anonymized_telemetry=False)
        self.client = (
            chromadb.PersistentClient(path=str(persist_dir), settings=settings)
            if persist_dir
            else chromadb.EphemeralClient(settings=settings)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def existing_ids(self) -> set[str]:
        """Return the set of document IDs already stored in the collection."""
        return set(self.collection.get(include=[])["ids"])

    def add(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        """Insert documents with their pre-computed embeddings."""
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, query_embedding: list[float], n_results: int) -> dict:
        """Return the *n_results* nearest neighbours for *query_embedding*."""
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "distances"],
        )
