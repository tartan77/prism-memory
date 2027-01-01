"""BGE backend wiring is testable without downloading models."""
import numpy as np
import pytest

from prism_memory.retrieval.bge import DEFAULT_EMBEDDER, DEFAULT_RERANKER, BGEDependencyError, load_bge, model_names
from prism_memory.retrieval.search import rank


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        # deterministic toy embeddings: counts of letters a/b
        out = []
        for text in texts:
            out.append([text.lower().count("a") + 0.1, text.lower().count("b") + 0.1])
        return np.asarray(out, dtype=float)


class FakeReranker:
    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return np.asarray([1.0 if "preferred" in doc else 0.0 for _, doc in pairs])


def test_dense_rank_uses_embedder_and_reranker_predictions():
    docs = [
        {"id": "a", "text": "aaa alpha", "group": "x", "time": "2026-01-01", "context": {}},
        {"id": "b", "text": "preferred bbb", "group": "y", "time": "2026-01-02", "context": {}},
    ]
    reranker = FakeReranker()
    ranked, trace = rank("alpha", docs, "hybrid", model=FakeEmbedder(), reranker=reranker)
    assert [d["id"] for d in ranked][0] == "b"
    assert trace["backend"] == "bge" and trace["reranker"] == "cross_encoder"
    assert reranker.calls == 1


def test_default_model_names_and_env(monkeypatch):
    monkeypatch.delenv("PRISM_RETRIEVAL_BACKEND", raising=False)
    assert model_names()["embedder"] == DEFAULT_EMBEDDER
    assert model_names()["reranker"] == DEFAULT_RERANKER


def test_missing_optional_dependency_has_actionable_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def blocked(name, *a, **kw):
        if name.startswith("sentence_transformers"):
            raise ImportError("no sentence-transformers")
        return real_import(name, *a, **kw)

    load_bge.cache_clear()
    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(BGEDependencyError, match="sentence-transformers"):
        load_bge("x", "y")
    load_bge.cache_clear()
