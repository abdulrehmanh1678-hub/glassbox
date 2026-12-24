"""A cache that recognises a question asked in other words."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from .text import numbers, terms

_NEGATIONS = {"not", "no", "never", "without", "cannot", "except"}


class SemanticCache:
    """Reuses an answer when a new question means the same as an earlier one.

    Vectors alone aren't safe here: "Skua 1" and "Skua 2" are almost the same vector and
    want different answers. So numbers, names and negations must match exactly.
    """

    def __init__(self, threshold: float = 0.93, size: int = 256):
        self.threshold = threshold
        self.size = size
        self._entries: OrderedDict[tuple[str, str], tuple[np.ndarray, Any]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _exact_parts(question: str) -> frozenset[str]:
        words = question.replace("n't", " not").split()
        names = {
            w.strip("?.,!'\"").removesuffix("'s").lower()
            for w in words[1:]
            if w[:1].isupper() and w != "I"
        }
        negations = _NEGATIONS & {w.strip("?.,!").lower() for w in words}
        return frozenset(names | negations | numbers(question))

    def get(self, scope: str, question: str, vector: np.ndarray) -> tuple[Any, str, float] | None:
        """The stored value, the question it was stored under, and how close that is."""
        exact = self._exact_parts(question)
        best: tuple[Any, str, float] | None = None
        with self._lock:
            for (entry_scope, known), (stored, value) in self._entries.items():
                if entry_scope != scope:
                    continue
                same = terms(known, True) == terms(question, True)
                score = 1.0 if same else float(stored @ vector)
                if score < self.threshold or (best and score <= best[2]):
                    continue
                if same or self._exact_parts(known) == exact:
                    best = (value, known, score)
            if best:
                self._entries.move_to_end((scope, best[1]))
        return best

    def put(self, scope: str, question: str, vector: np.ndarray, value: Any) -> None:
        with self._lock:
            self._entries[(scope, question)] = (vector, value)
            while len(self._entries) > self.size:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
