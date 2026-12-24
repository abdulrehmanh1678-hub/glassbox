"""Byte-pair encoding: start from bytes, then keep merging the most common pair."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

# A piece is a word with its leading space, a run of digits, punctuation or white space.
_PIECES = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\w\s]+|_+|\s+(?!\S)|\s+")


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = merges
        self.ranks = {pair: 256 + i for i, pair in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new in self.ranks.items():
            self.vocab[new] = self.vocab[a] + self.vocab[b]
        self._cache: dict[str, list[int]] = {}

    @property
    def size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> Tokenizer:
        words = Counter(_PIECES.findall(text))
        pieces = [list(word.encode()) for word in words]
        counts = list(words.values())
        pairs: Counter[tuple[int, int]] = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, piece in enumerate(pieces):
            for pair in pairwise(piece):
                pairs[pair] += counts[i]
                where[pair].add(i)

        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size and pairs:
            best = max(pairs, key=lambda p: (pairs[p], p))
            if pairs[best] < 2:
                break
            new = 256 + len(merges)
            merges.append(best)
            # Only the words that contain the pair change, so update just their counts.
            for i in list(where[best]):
                for pair in pairwise(pieces[i]):
                    pairs[pair] -= counts[i]
                    where[pair].discard(i)
                    if pairs[pair] <= 0:
                        del pairs[pair]
                pieces[i] = _merge(pieces[i], best, new)
                for pair in pairwise(pieces[i]):
                    pairs[pair] += counts[i]
                    where[pair].add(i)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in _PIECES.findall(text):
            if piece not in self._cache:
                self._cache[piece] = self._encode_piece(piece)
            out.extend(self._cache[piece])
        return out

    def _encode_piece(self, piece: str) -> list[int]:
        ids = list(piece.encode())
        while len(ids) > 1:
            # Apply merges in the order they were learned.
            pair = min(pairwise(ids), key=lambda p: self.ranks.get(p, 1 << 30))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, self.ranks[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode(errors="replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.merges), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls([(a, b) for a, b in json.loads(path.read_text(encoding="utf-8"))])


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
