"""Optional real BGE embeddings + cross-encoder reranker backend.

Dependencies are intentionally optional so the offline/small footprint install
still works: ``sentence-transformers`` pulls in PyTorch.  Enable with
``PRISM_RETRIEVAL_BACKEND=bge`` or pass the objects to ``rank``/``retrieve``.
No network access happens at query time when the Hugging Face cache already
holds the models; otherwise the first load downloads the public checkpoints.
"""
from __future__ import annotations

from functools import lru_cache
import os

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class BGEDependencyError(RuntimeError):
    pass


@lru_cache(maxsize=2)
def load_bge(embedder_name: str = DEFAULT_EMBEDDER, reranker_name: str = DEFAULT_RERANKER,
             *, device: str | None = None):
    """Return ``(embedder, reranker)`` loaded from public checkpoints."""
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:  # optional dependency
        raise BGEDependencyError(
            "BGE backend needs sentence-transformers and torch installed "
            "(pip install sentence-transformers torch)"
        ) from exc
    embedder = SentenceTransformer(embedder_name, device=device)
    reranker = CrossEncoder(reranker_name, device=device)
    return embedder, reranker


class CachedEmbedder:
    """Small LRU-ish text cache around a SentenceTransformer-like embedder.

    Retrieval calls encode the query together with the authorized candidate
    documents on every request.  Real corpus documents repeat across many
    queries, so caching their normalized vectors keeps real BGE retrieval
    practical on CPU without changing ranking semantics.
    """

    def __init__(self, model, max_items: int = 20000):
        self.model = model
        self.max_items = max_items
        self._cache: dict[str, object] = {}

    def encode(self, texts, normalize_embeddings: bool = True, **kwargs):
        import numpy as np
        keys = [str(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        if missing:
            vectors = self.model.encode(missing, normalize_embeddings=normalize_embeddings, **kwargs)
            if len(missing) == 1 and getattr(vectors, "ndim", 1) == 1:
                vectors = [vectors]
            for key, vector in zip(missing, vectors):
                if len(self._cache) >= self.max_items:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = vector
        return np.vstack([self._cache[k] for k in keys])


def backend_from_env():
    """Return ``(embedder, reranker)`` when PRISM_RETRIEVAL_BACKEND=bge, else None."""
    if os.getenv("PRISM_RETRIEVAL_BACKEND", "").strip().lower() not in ("bge", "bge-rerank", "bge_rerank"):
        return None
    return load_bge(
        os.getenv("PRISM_BGE_MODEL", DEFAULT_EMBEDDER),
        os.getenv("PRISM_BGE_RERANKER", DEFAULT_RERANKER),
        device=os.getenv("PRISM_BGE_DEVICE") or None,
    )


def model_names() -> dict[str, str]:
    return {
        "embedder": os.getenv("PRISM_BGE_MODEL", DEFAULT_EMBEDDER),
        "reranker": os.getenv("PRISM_BGE_RERANKER", DEFAULT_RERANKER),
        "enabled_env": os.getenv("PRISM_RETRIEVAL_BACKEND", ""),
    }
