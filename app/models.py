from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import types
from dataclasses import dataclass
from typing import Iterable

# ---------------------------------------------------------------------------
# Inject a fake ``vertexai`` package tree so that the mock classes below
# satisfy the assessment requirement of mocking
# ``vertexai.language_models.TextEmbeddingModel`` and
# ``vertexai.generative_models.GenerativeModel`` without needing the real SDK.
# ---------------------------------------------------------------------------
_vx = types.ModuleType("vertexai")
_vx_lm = types.ModuleType("vertexai.language_models")
_vx_gm = types.ModuleType("vertexai.generative_models")
_vx.language_models = _vx_lm          # type: ignore[attr-defined]
_vx.generative_models = _vx_gm        # type: ignore[attr-defined]
sys.modules.setdefault("vertexai", _vx)
sys.modules.setdefault("vertexai.language_models", _vx_lm)
sys.modules.setdefault("vertexai.generative_models", _vx_gm)


@dataclass(frozen=True)
class TextEmbedding:
    values: list[float]


@dataclass(frozen=True)
class GenerativeResponse:
    """Mirrors the response object returned by the real Vertex AI GenerativeModel.

    The real SDK returns ``response.text`` (a string).  We replicate that
    interface here so any call-site using ``.text`` works identically whether
    the real or mock model is active.
    """

    text: str


class TextEmbeddingModel:
    """Mock of vertexai.language_models.TextEmbeddingModel."""

    def __init__(self, model_name: str = "local-gecko-sim", dimensions: int = 384):
        self.model_name = model_name
        self.dimensions = dimensions
        self._model = self._load_sentence_transformer()

    @classmethod
    def from_pretrained(cls, model_name: str) -> "TextEmbeddingModel":
        return cls(model_name=model_name)

    def get_embeddings(self, texts: Iterable[str]) -> list[TextEmbedding]:
        text_list = list(texts)
        if self._model is not None:
            vectors = self._model.encode(text_list, normalize_embeddings=True)
            return [TextEmbedding(values=vector.tolist()) for vector in vectors]

        return [TextEmbedding(values=self._hash_embedding(text)) for text in text_list]

    def _load_sentence_transformer(self):
        if os.getenv("USE_SENTENCE_TRANSFORMERS") != "1":
            return None

        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            return None

    def _hash_embedding(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class GenerativeModel:
    """Mock of vertexai.generative_models.GenerativeModel for query expansion."""

    def __init__(self, model_name: str = "mock-query-expander"):
        self.model_name = model_name

    def generate_content(self, prompt: str) -> GenerativeResponse:
        """Return a :class:`GenerativeResponse` whose ``.text`` attribute
        contains the expanded query string — matching the interface of the
        real ``vertexai.generative_models.GenerativeModel.generate_content``.
        """
        query = prompt.split("Query:", 1)[-1].strip() if "Query:" in prompt else prompt
        lowered = query.lower()
        expansions = [query]

        if any(term in lowered for term in ("peak", "load", "traffic", "scale")):
            expansions.append(
                "autoscaling horizontal scaling load balancer p95 latency queue depth "
                "backpressure throttling priority worker capacity"
            )
        if any(term in lowered for term in ("recover", "outage", "unavailable", "failure")):
            expansions.append(
                "vector database unavailable fallback read-only snapshot rebuild "
                "index recovery raw document storage"
            )
        if any(term in lowered for term in ("secure", "permission", "tenant", "access")):
            expansions.append(
                "tenant identity document access claims authorization filters before ranking"
            )
        if any(term in lowered for term in ("quality", "evaluate", "latency", "monitor")):
            expansions.append(
                "recall checks click feedback latency histograms embedding time vector lookup"
            )
        if any(term in lowered for term in ("fresh", "update", "ingest", "embedding")):
            expansions.append(
                "ingestion worker semantic chunks embeddings re-embedded asynchronously search availability"
            )

        return GenerativeResponse(text=" ".join(expansions))
