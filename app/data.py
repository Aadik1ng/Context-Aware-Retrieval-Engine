TECHNICAL_PARAGRAPHS = [
    {
        "id": "autoscaling",
        "text": (
            "The serving tier runs behind a regional load balancer and scales "
            "horizontally from three to twenty instances. CPU utilization, "
            "request queue depth, and p95 latency are used as autoscaling "
            "signals during peak traffic windows."
        ),
    },
    {
        "id": "backpressure",
        "text": (
            "When traffic spikes faster than the autoscaler can react, the API "
            "gateway applies backpressure with token bucket throttling. "
            "Non-critical batch requests are delayed while interactive requests "
            "keep priority access to worker capacity."
        ),
    },
    {
        "id": "cache",
        "text": (
            "A two-layer cache reduces repeated reads. Hot document metadata is "
            "kept in memory for seconds, while normalized retrieval results are "
            "cached in Redis for minutes using tenant-aware cache keys."
        ),
    },
    {
        "id": "embedding-refresh",
        "text": (
            "The ingestion worker splits documents into semantic chunks, creates "
            "embeddings, and writes vectors to the collection. Updated documents "
            "are re-embedded asynchronously so search availability is not blocked."
        ),
    },
    {
        "id": "incident-recovery",
        "text": (
            "If the vector database is unavailable, the system falls back to a "
            "read-only snapshot of the latest successful index. Operators can "
            "rebuild the Chroma collection from raw document storage."
        ),
    },
    {
        "id": "observability",
        "text": (
            "Search quality is monitored with recall checks, click feedback, and "
            "latency histograms. Dashboards separate embedding time, vector lookup "
            "time, reranking time, and answer generation time."
        ),
    },
    {
        "id": "security",
        "text": (
            "Every retrieval request includes tenant identity and document access "
            "claims. Filters are applied before ranking so users cannot retrieve "
            "chunks from workspaces they are not allowed to inspect."
        ),
    },
    {
        "id": "query-expansion",
        "text": (
            "Query expansion rewrites ambiguous user questions into retrieval "
            "friendly language. It adds domain terms such as autoscaling, "
            "throttling, cache, latency, and index recovery when those concepts "
            "match the user's intent."
        ),
    },
]
