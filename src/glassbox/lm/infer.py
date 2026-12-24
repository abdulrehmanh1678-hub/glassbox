"""Run the trained model with NumPy only: no PyTorch on the server.

The same mathematics as `model.py`, with a key-value cache, int8 weights and samplers. It
also returns the attention weights, which the page draws.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import Tokenizer


def quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Store each row as int8 plus one scale: a quarter of the size of float32."""
    scale = np.abs(weights).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    return np.round(weights / scale).astype(np.int8), scale.astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return np.asarray(x / x.sum(axis=-1, keepdims=True))


@dataclass
class State:
    """The keys and values of every token so far."""

    length: int = 0
    keys: list[np.ndarray] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    attention: list[np.ndarray] = field(default_factory=list)


class TinyLM:
    def __init__(
        self, weights: dict[str, np.ndarray], config: dict[str, Any], tokenizer: Tokenizer
    ):
        self.w, self.config, self.tokenizer = weights, config, tokenizer
        size = config["width"] // config["heads"]
        speeds = 1.0 / 10_000 ** (np.arange(0, size, 2) / size)
        angles = np.outer(np.arange(config["context"]), speeds)
        self._cos, self._sin = np.cos(angles).astype("f4"), np.sin(angles).astype("f4")

    @classmethod
    def load(cls, folder: Path) -> TinyLM:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        weights: dict[str, np.ndarray] = {}
        with np.load(folder / "weights.npz") as file:
            for name in file.files:
                if name.endswith(":scale"):
                    continue
                values = file[name].astype(np.float32)
                scale = f"{name}:scale"
                weights[name] = values * file[scale] if scale in file.files else values
        return cls(weights, config, Tokenizer.load(folder / "tokenizer.json"))

    @staticmethod
    def save_weights(path: Path, weights: dict[str, np.ndarray]) -> None:
        out: dict[str, np.ndarray] = {}
        for name, values in weights.items():
            if values.ndim == 2:
                out[name], out[f"{name}:scale"] = quantize(values)
            else:
                out[name] = values.astype(np.float32)
        np.savez_compressed(path, **out)  # type: ignore[arg-type]

    def forward(self, ids: list[int], state: State | None = None) -> np.ndarray:
        """Scores for the next token after each of `ids`."""
        state = state or State()
        c, w = self.config, self.w
        start, length = state.length, len(ids)
        total = start + length
        if total > c["context"]:
            raise ValueError(f"{total} tokens don't fit a context of {c['context']}")
        heads, size = c["heads"], c["width"] // c["heads"]
        cos, sin = self._cos[start:total], self._sin[start:total]
        future = np.triu(np.ones((length, total), dtype=bool), start + 1)
        state.attention = []

        def split(x: np.ndarray) -> np.ndarray:
            return x.reshape(length, heads, size).transpose(1, 0, 2)

        x = w["embed.weight"][ids]
        for i in range(c["layers"]):
            p = f"blocks.{i}."
            h = self._norm(x, w[p + "norm1.weight"])
            q = self._rotate(split(h @ w[p + "attention.query.weight"].T), cos, sin)
            k = self._rotate(split(h @ w[p + "attention.key.weight"].T), cos, sin)
            v = split(h @ w[p + "attention.value.weight"].T)
            if start:
                k = np.concatenate((state.keys[i], k), axis=1)
                v = np.concatenate((state.values[i], v), axis=1)
                state.keys[i], state.values[i] = k, v
            else:
                state.keys.append(k)
                state.values.append(v)
            scores = q @ k.transpose(0, 2, 1) / np.sqrt(size)
            scores[:, future] = -np.inf
            weights = softmax(scores)
            state.attention.append(weights)
            mixed = (weights @ v).transpose(1, 0, 2).reshape(length, -1)
            x = x + mixed @ w[p + "attention.out.weight"].T
            h = self._norm(x, w[p + "norm2.weight"])
            gate = h @ w[p + "feed.gate.weight"].T
            gate = gate / (1 + np.exp(-gate))
            x = x + (gate * (h @ w[p + "feed.up.weight"].T)) @ w[p + "feed.down.weight"].T
        state.length = total
        return np.asarray(self._norm(x, w["norm.weight"]) @ w["embed.weight"].T)

    @staticmethod
    def _norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return np.asarray(x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * weight)

    @staticmethod
    def _rotate(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        a, b = x[..., 0::2], x[..., 1::2]
        return np.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(x.shape)

    def loss(self, ids: list[int]) -> float:
        """Average surprise per token, in nats."""
        size = self.config["context"]
        total, count = 0.0, 0
        for i in range(0, len(ids) - 1, size):
            window = ids[i : i + size + 1]
            if len(window) < 2:
                break
            logits = self.forward(window[:-1])
            # Work in logs: a tiny constant inside log(p + e) would hide the worst mistakes.
            top = logits.max(axis=-1, keepdims=True)
            log_p = logits - top - np.log(np.exp(logits - top).sum(axis=-1, keepdims=True))
            total -= float(log_p[np.arange(len(window) - 1), window[1:]].sum())
            count += len(window) - 1
        return total / count

    def generate(
        self,
        prompt: str,
        tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> str:
        rng = np.random.default_rng(seed)
        ids = self.tokenizer.encode(prompt)[-self.config["context"] // 2 :] or [10]
        state = State()
        logits = self.forward(ids, state)[-1]
        out: list[int] = []
        for _ in range(tokens):
            p = filter_probabilities(logits, temperature, top_k, top_p)
            out.append(int(rng.choice(len(p), p=p)))
            if state.length == self.config["context"]:
                # Out of room: start again from the recent half.
                state = State()
                logits = self.forward((ids + out)[-self.config["context"] // 2 :], state)[-1]
            else:
                logits = self.forward([out[-1]], state)[-1]
        return self.tokenizer.decode(out)


def filter_probabilities(
    logits: np.ndarray, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0
) -> np.ndarray:
    """Turn scores into probabilities, then cut off the unlikely tail."""
    if temperature <= 0:
        greedy = np.zeros(len(logits))
        greedy[int(logits.argmax())] = 1
        return greedy
    p = softmax(logits.astype(np.float64) / temperature)
    order = np.argsort(-p, kind="stable")
    keep = np.ones(len(p), dtype=bool)
    if top_k > 0:
        keep[top_k:] = False
    if top_p < 1:
        # Keep the smallest set that reaches top_p, so the token that crosses the line stays.
        keep &= np.cumsum(p[order]) - p[order] < top_p
    p[order[~keep]] = 0
    return np.asarray(p / p.sum())
