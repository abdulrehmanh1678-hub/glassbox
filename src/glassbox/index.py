"""Search indexes, written out in full: BM25, exact vectors and an HNSW graph."""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from .text import terms


class BM25:
    """Keyword search. Rare words count more, repeats count less and less."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = np.zeros(len(texts))
        for i, text in enumerate(texts):
            counts = Counter(terms(text))
            self.lengths[i] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((i, count))
        self.average = float(self.lengths.mean()) if len(texts) else 0.0

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self.lengths)
        for term in set(terms(query)):
            matches = self.postings.get(term, [])
            if not matches:
                continue
            idf = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            for i, count in matches:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                scores[i] += idf * count * (self.k1 + 1) / (count + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


class FlatIndex:
    """Compares the query with every vector. Exact, and fast up to a few hundred thousand."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not len(self.vectors):
            return []
        scores = self.vectors @ query
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(i), float(scores[i])) for i in top[np.argsort(-scores[top], kind="stable")]]


class HNSW:
    """Hierarchical navigable small world graph (Malkov and Yashunin, 2016).

    Sparse upper layers find the right neighbourhood in a few hops. The bottom layer holds
    every vector and is searched with a beam of width `ef`. A wider beam finds more of the
    true neighbours and compares more vectors.
    """

    def __init__(self, dim: int, m: int = 12, ef_construction: int = 80, seed: int = 0):
        self.m = m
        self.ef_construction = ef_construction
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.count = 0
        self.layers: list[dict[int, list[int]]] = []
        self.entry = -1
        self.comparisons = 0
        self._random = random.Random(seed)
        self._scale = 1 / math.log(m)

    def add(self, vector: np.ndarray) -> int:
        node = self.count
        if node == len(self.vectors):
            grown = np.zeros((max(64, 2 * node), self.vectors.shape[1]), dtype=np.float32)
            grown[:node] = self.vectors[:node]
            self.vectors = grown
        self.vectors[node] = vector
        self.count += 1

        level = int(-math.log(1 - self._random.random()) * self._scale)
        entry = [self.entry] if self.entry >= 0 else []
        for layer in range(len(self.layers) - 1, level, -1):
            entry = [self._beam(vector, entry, 1, layer)[0][1]]
        for layer in range(min(level, len(self.layers) - 1), -1, -1):
            found = self._beam(vector, entry, self.ef_construction, layer)
            graph = self.layers[layer]
            graph[node] = self._diverse(found, self.m)
            limit = self.m * 2 if layer == 0 else self.m
            for neighbour in graph[node]:
                links = graph[neighbour]
                links.append(node)
                if len(links) > limit:
                    distance = self._distance(self.vectors[neighbour], links)
                    graph[neighbour] = self._diverse(
                        sorted(zip(distance.tolist(), links, strict=True)), limit
                    )
            entry = [i for _, i in found]
        while len(self.layers) <= level:
            self.layers.append({node: []})
            self.entry = node
        return node

    def search(self, query: np.ndarray, k: int, ef: int = 50) -> list[tuple[int, float]]:
        if self.entry < 0:
            return []
        entry = [self.entry]
        for layer in range(len(self.layers) - 1, 0, -1):
            entry = [self._beam(query, entry, 1, layer)[0][1]]
        found = self._beam(query, entry, max(ef, k), 0)[:k]
        return [(i, 1 - distance) for distance, i in found]

    def _distance(self, query: np.ndarray, nodes: list[int]) -> np.ndarray:
        self.comparisons += len(nodes)
        return np.asarray(1 - self.vectors[nodes] @ query)

    def _beam(
        self, query: np.ndarray, entry: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Walk the layer greedily, keeping the `ef` closest nodes seen."""
        graph = self.layers[layer]
        seen = set(entry)
        start = list(zip(self._distance(query, entry).tolist(), entry, strict=True))
        queue = start.copy()
        heapq.heapify(queue)
        best = [(-d, i) for d, i in start]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while queue:
            distance, node = heapq.heappop(queue)
            if len(best) >= ef and distance > -best[0][0]:
                break
            fresh = [i for i in graph[node] if i not in seen]
            if not fresh:
                continue
            seen.update(fresh)
            for d, i in zip(self._distance(query, fresh).tolist(), fresh, strict=True):
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(queue, (d, i))
                    heapq.heappush(best, (-d, i))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def _diverse(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        """Prefer links in different directions, which keeps clusters reachable."""
        if len(candidates) <= 1:
            return [node for _, node in candidates]
        vectors = self.vectors[[node for _, node in candidates]]
        alike = (vectors @ vectors.T).tolist()
        chosen: list[int] = []  # positions in `candidates`
        skipped: list[int] = []
        for i, (distance, _) in enumerate(candidates):
            if len(chosen) >= limit:
                break
            row = alike[i]
            if any(row[c] > 1 - distance for c in chosen):
                skipped.append(i)
            else:
                chosen.append(i)
        return [candidates[i][1] for i in chosen + skipped[: limit - len(chosen)]]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Merge rankings by position, because BM25 and cosine scores have different scales."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            scores[item] += 1 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def maximal_marginal_relevance(
    relevance: Sequence[float], vectors: np.ndarray, k: int, balance: float = 0.7
) -> list[int]:
    """Pick items that are relevant but not repeats of what is already picked."""
    left = list(range(len(relevance)))
    chosen: list[int] = []
    while left and len(chosen) < k:

        def value(i: int) -> float:
            repeat = float(np.max(vectors[chosen] @ vectors[i])) if chosen else 0.0
            return balance * relevance[i] - (1 - balance) * repeat

        best = max(left, key=value)
        chosen.append(best)
        left.remove(best)
    return chosen
