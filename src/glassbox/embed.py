"""Embedding and reranking models. Both run on this machine, through ONNX."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import cached_property, lru_cache
from typing import Any, Protocol

import numpy as np

from .text import terms


class Embedder(Protocol):
    name: str
    dim: int

    def documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


def unit(vectors: np.ndarray) -> np.ndarray:
    """Scale to length one, so that a dot product is the cosine."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.asarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)


class FastEmbedder:
    """bge-small: 384 numbers per text, about 70 MB, no GPU needed."""

    dim = 384

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5"):
        self.name = name
        self._embed_query = lru_cache(maxsize=1024)(self._query)

    @cached_property
    def _model(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(self.name)

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return unit(np.array(list(self._model.embed(list(texts)))))

    def query(self, text: str) -> np.ndarray:
        return self._embed_query(text)

    def _query(self, text: str) -> np.ndarray:
        return unit(np.array(next(iter(self._model.query_embed(text)))))


class HashEmbedder:
    """Hashed bag of words. No download and no understanding: for tests."""

    name = "hash"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim)
        for term in terms(text):
            digest = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "big")
            vector[digest % self.dim] += 1 if digest >> 63 else -1
        return vector

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return unit(np.array([self._one(t) for t in texts]))

    def query(self, text: str) -> np.ndarray:
        return unit(self._one(text))


class CrossEncoder:
    """Reads the question and a passage together. Slower than comparing vectors, and sharper."""

    def __init__(self, name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        self.name = name

    @cached_property
    def _model(self) -> Any:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(self.name)

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))] if texts else []


class OverlapReranker:
    """Share of the question's words that a passage has. For tests."""

    name = "overlap"

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        wanted = set(terms(query))
        return [12 * len(wanted & set(terms(t))) / max(1, len(wanted)) - 6 for t in texts]
