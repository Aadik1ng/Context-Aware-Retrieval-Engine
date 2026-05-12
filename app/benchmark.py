from __future__ import annotations

import json

from app.retrieval import RetrievalEngine


BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What happens if the vector database has an outage?",
    "How are permissions enforced during retrieval?",
]


def run_benchmark() -> dict:
    engine = RetrievalEngine()
    inserted = engine.ingest()
    return {
        "dataset_chunks_inserted": inserted,
        "top_k": 3,
        "comparisons": [engine.compare(query, top_k=3) for query in BENCHMARK_QUERIES],
    }


def main() -> None:
    print(json.dumps(run_benchmark(), indent=2))


if __name__ == "__main__":
    main()
