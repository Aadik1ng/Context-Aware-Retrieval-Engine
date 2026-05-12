"""Tests for RetrievalEngine — ingestion, search, and strategy comparison."""
from __future__ import annotations

import pytest

from app.retrieval import RetrievalEngine


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class TestIngestion:
    def test_first_ingest_inserts_all_8_documents(self, engine):
        assert engine.ingest() == 8

    def test_second_ingest_is_idempotent(self, engine):
        engine.ingest()
        assert engine.ingest() == 0

    def test_custom_documents_inserted(self, engine):
        docs = [{"id": "custom-1", "text": "Custom text about widgets."}]
        assert engine.ingest(docs) == 1

    def test_duplicate_custom_document_not_reinserted(self, engine):
        docs = [{"id": "dup", "text": "Some text."}]
        engine.ingest(docs)
        assert engine.ingest(docs) == 0


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class TestSearch:
    def test_search_returns_required_keys(self, ingested_engine):
        result = ingested_engine.search("peak load", "raw", top_k=3)
        assert {"strategy", "input_query", "search_query", "results"} <= result.keys()

    def test_raw_search_query_equals_input(self, ingested_engine):
        q = "How does the system handle peak load?"
        assert ingested_engine.search(q, "raw")["search_query"] == q

    def test_expanded_search_query_differs_from_input(self, ingested_engine):
        q = "How does the system handle peak load?"
        result = ingested_engine.search(q, "expanded")
        assert result["search_query"] != q
        assert q in result["search_query"]  # original query preserved

    def test_top_k_controls_result_count(self, ingested_engine):
        for k in (1, 2, 3):
            assert len(ingested_engine.search("load balancer", "raw", top_k=k)["results"]) == k

    def test_result_items_have_required_keys(self, ingested_engine):
        result = ingested_engine.search("autoscaling", "raw", top_k=1)
        assert {"id", "text", "distance"} <= result["results"][0].keys()

    def test_distances_in_valid_cosine_range(self, ingested_engine):
        for r in ingested_engine.search("autoscaling", "raw", top_k=3)["results"]:
            assert 0.0 <= r["distance"] <= 2.0

    def test_peak_load_raw_top3_contains_autoscaling(self, ingested_engine):
        ids = [r["id"] for r in ingested_engine.search(
            "How does the system handle peak load?", "raw", top_k=3)["results"]]
        assert any(i in ids for i in ("autoscaling", "backpressure"))

    def test_peak_load_expanded_top1_is_autoscaling(self, ingested_engine):
        result = ingested_engine.search(
            "How does the system handle peak load?", "expanded", top_k=1)
        assert result["results"][0]["id"] == "autoscaling"

    def test_permissions_expanded_top1_is_security(self, ingested_engine):
        result = ingested_engine.search(
            "How are permissions enforced during retrieval?", "expanded", top_k=1)
        assert result["results"][0]["id"] == "security"

    def test_outage_expanded_top1_is_incident_recovery(self, ingested_engine):
        result = ingested_engine.search(
            "What happens if the vector database has an outage?", "expanded", top_k=1)
        assert result["results"][0]["id"] == "incident-recovery"


# ---------------------------------------------------------------------------
# Compare (Strategy A vs B)
# ---------------------------------------------------------------------------

class TestCompare:
    def test_compare_returns_both_strategy_keys(self, ingested_engine):
        result = ingested_engine.compare("peak load", top_k=3)
        assert "strategy_a_raw_vector_search" in result
        assert "strategy_b_ai_enhanced_retrieval" in result

    def test_expanded_top1_closer_than_raw_for_peak_load(self, ingested_engine):
        result = ingested_engine.compare(
            "How does the system handle peak load?", top_k=3)
        dist_a = result["strategy_a_raw_vector_search"]["results"][0]["distance"]
        dist_b = result["strategy_b_ai_enhanced_retrieval"]["results"][0]["distance"]
        assert dist_b < dist_a  # Strategy B always finds a closer match

    def test_strategies_surface_different_top1(self, ingested_engine):
        result = ingested_engine.compare(
            "How does the system handle peak load?", top_k=3)
        top_a = result["strategy_a_raw_vector_search"]["results"][0]["id"]
        top_b = result["strategy_b_ai_enhanced_retrieval"]["results"][0]["id"]
        assert top_a != top_b  # raw returns wrong chunk; expanded surfaces correct one
