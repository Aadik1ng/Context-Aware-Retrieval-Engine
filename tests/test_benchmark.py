"""Tests for the benchmark runner output structure."""
from __future__ import annotations

from app.benchmark import BENCHMARK_QUERIES, run_benchmark


class TestBenchmarkStructure:
    def test_has_required_top_level_keys(self):
        result = run_benchmark()
        assert {"dataset_chunks_inserted", "top_k", "comparisons"} <= result.keys()

    def test_inserts_8_chunks_on_first_run(self):
        """dataset_chunks_inserted is 8 on a cold collection, 0 on a warm one.
        Either way the benchmark must contain exactly 8 total chunks."""
        result = run_benchmark()
        assert result["dataset_chunks_inserted"] in (0, 8)

    def test_top_k_is_3(self):
        assert run_benchmark()["top_k"] == 3

    def test_exactly_3_comparisons(self):
        assert len(run_benchmark()["comparisons"]) == 3

    def test_required_query_present(self):
        assert "How does the system handle peak load?" in BENCHMARK_QUERIES

    def test_each_comparison_has_both_strategies(self):
        for comp in run_benchmark()["comparisons"]:
            assert "strategy_a_raw_vector_search" in comp
            assert "strategy_b_ai_enhanced_retrieval" in comp

    def test_each_strategy_returns_3_results(self):
        for comp in run_benchmark()["comparisons"]:
            assert len(comp["strategy_a_raw_vector_search"]["results"]) == 3
            assert len(comp["strategy_b_ai_enhanced_retrieval"]["results"]) == 3

    def test_strategy_b_distance_improves_on_a(self):
        """Strategy B top-1 cosine distance must be lower than Strategy A for all queries."""
        for comp in run_benchmark()["comparisons"]:
            dist_a = comp["strategy_a_raw_vector_search"]["results"][0]["distance"]
            dist_b = comp["strategy_b_ai_enhanced_retrieval"]["results"][0]["distance"]
            assert dist_b < dist_a, (
                f"Strategy B did not improve on A for query: {comp['input_query']}"
            )
