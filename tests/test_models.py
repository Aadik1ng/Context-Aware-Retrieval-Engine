"""Tests for mocked Vertex AI model classes and the vertexai namespace shim."""
from __future__ import annotations

import math
import sys

import pytest

from app.models import GenerativeModel, GenerativeResponse, TextEmbedding, TextEmbeddingModel


# ---------------------------------------------------------------------------
# Vertex AI namespace shim
# ---------------------------------------------------------------------------

class TestVertexAINamespaceShim:
    """Verify that the fake vertexai package is registered in sys.modules."""

    def test_vertexai_registered(self):
        assert "vertexai" in sys.modules

    def test_vertexai_language_models_registered(self):
        assert "vertexai.language_models" in sys.modules

    def test_vertexai_generative_models_registered(self):
        assert "vertexai.generative_models" in sys.modules


# ---------------------------------------------------------------------------
# TextEmbeddingModel  (mocks vertexai.language_models.TextEmbeddingModel)
# ---------------------------------------------------------------------------

class TestTextEmbeddingModel:
    def test_from_pretrained_returns_instance(self):
        model = TextEmbeddingModel.from_pretrained("textembedding-gecko@001")
        assert isinstance(model, TextEmbeddingModel)

    def test_get_embeddings_count_matches_input(self, embedding_model):
        texts = ["alpha", "beta", "gamma"]
        assert len(embedding_model.get_embeddings(texts)) == 3

    def test_returns_text_embedding_instances(self, embedding_model):
        embeddings = embedding_model.get_embeddings(["test"])
        assert all(isinstance(e, TextEmbedding) for e in embeddings)

    def test_dimension_matches_model_setting(self, embedding_model):
        embeddings = embedding_model.get_embeddings(["test"])
        assert len(embeddings[0].values) == embedding_model.dimensions

    def test_embeddings_are_unit_normalized(self, embedding_model):
        embeddings = embedding_model.get_embeddings(["normalize me"])
        norm = math.sqrt(sum(v ** 2 for v in embeddings[0].values))
        assert abs(norm - 1.0) < 1e-6

    def test_deterministic_for_same_text(self, embedding_model):
        e1 = embedding_model.get_embeddings(["deterministic"])
        e2 = embedding_model.get_embeddings(["deterministic"])
        assert e1[0].values == e2[0].values

    def test_different_texts_produce_different_embeddings(self, embedding_model):
        e1 = embedding_model.get_embeddings(["alpha"])
        e2 = embedding_model.get_embeddings(["beta"])
        assert e1[0].values != e2[0].values


# ---------------------------------------------------------------------------
# GenerativeModel  (mocks vertexai.generative_models.GenerativeModel)
# ---------------------------------------------------------------------------

class TestGenerativeModel:
    def test_generate_content_returns_generative_response(self, generative_model):
        resp = generative_model.generate_content("Query: autoscaling?")
        assert isinstance(resp, GenerativeResponse)

    def test_response_has_text_attribute(self, generative_model):
        resp = generative_model.generate_content("Query: anything")
        assert isinstance(resp.text, str) and resp.text

    def test_peak_load_expansion_adds_autoscaling(self, generative_model):
        resp = generative_model.generate_content("Query: How does the system handle peak load?")
        assert "autoscaling" in resp.text

    def test_outage_expansion_adds_fallback(self, generative_model):
        resp = generative_model.generate_content("Query: What happens during an outage?")
        assert "fallback" in resp.text

    def test_permission_expansion_adds_authorization(self, generative_model):
        resp = generative_model.generate_content("Query: How are permissions enforced?")
        assert "authorization" in resp.text

    def test_no_keyword_match_returns_original_only(self, generative_model):
        resp = generative_model.generate_content("Query: Tell me about cooking pasta")
        assert resp.text == "Tell me about cooking pasta"

    def test_original_query_preserved_in_expansion(self, generative_model):
        query = "How does the system handle peak load?"
        resp = generative_model.generate_content(f"Query: {query}")
        assert query in resp.text
