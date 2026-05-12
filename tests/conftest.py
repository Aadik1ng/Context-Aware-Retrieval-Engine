"""Shared pytest fixtures for the retrieval pipeline test suite."""
from __future__ import annotations

import uuid

import pytest

from app.models import GenerativeModel, TextEmbeddingModel
from app.retrieval import RetrievalEngine


@pytest.fixture
def embedding_model() -> TextEmbeddingModel:
    return TextEmbeddingModel.from_pretrained("textembedding-gecko@mock-local")


@pytest.fixture
def generative_model() -> GenerativeModel:
    return GenerativeModel()


@pytest.fixture
def engine() -> RetrievalEngine:
    """Fresh in-memory engine with an isolated collection name per test."""
    return RetrievalEngine(collection_name=f"test_{uuid.uuid4().hex}")


@pytest.fixture
def ingested_engine(engine: RetrievalEngine) -> RetrievalEngine:
    """Engine with the full 8-paragraph dataset already ingested."""
    engine.ingest()
    return engine

