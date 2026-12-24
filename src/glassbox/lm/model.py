"""A GPT in the style of Llama: rotary positions, RMS norm, SwiGLU and no biases."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    vocab: int = 1024
    context: int = 128
    width: int = 128
    layers: int = 4
    heads: int = 4
    hidden: int = 352
    dropout: float = 0.1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def rotary_angles(config: ModelConfig) -> tuple[Tensor, Tensor]:
    """One rotation speed for each pair of features, one angle for each position."""
    size = config.width // config.heads
    speeds = 1.0 / 10_000 ** (torch.arange(0, size, 2).float() / size)
    angles = torch.outer(torch.arange(config.context).float(), speeds)
    return angles.cos(), angles.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Turn each feature pair by its position's angle.

    The dot product of two rotated vectors depends on how far apart they are, so attention
    learns relative positions.
    """
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.query = nn.Linear(config.width, config.width, bias=False)
        self.key = nn.Linear(config.width, config.width, bias=False)
        self.value = nn.Linear(config.width, config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: list[Tensor] | None) -> Tensor:
        batch, length, width = x.shape

        def split(t: Tensor) -> Tensor:
            return t.view(batch, length, self.heads, width // self.heads).transpose(1, 2)

        q = rotate(split(self.query(x)), cos, sin)
        k = rotate(split(self.key(x)), cos, sin)
        v = split(self.value(x))
        if cache is not None:
            # Keys and values of earlier tokens never change, so keep them.
            if cache:
                k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
            cache[:] = [k, v]
        # Row i may look at everything up to its own position and nothing after it.
        past = k.shape[2] - length
        visible = torch.ones(length, k.shape[2], dtype=torch.bool, device=x.device).tril(past)
        # softmax(q @ k / sqrt(size)) @ v, in one fast kernel. `infer.py` spells it out.
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        return self.out(mixed.transpose(1, 2).reshape(batch, length, width))


class FeedForward(nn.Module):
    """SwiGLU: one branch decides how much of the other gets through."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.width), RMSNorm(config.width)
        self.attention = Attention(config)
        self.feed = FeedForward(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: list[Tensor] | None) -> Tensor:
        x = x + self.dropout(self.attention(self.norm1(x), cos, sin, cache))
        return x + self.dropout(self.feed(self.norm2(x)))


class GPT(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        cos, sin = rotary_angles(config)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, parameter in self.named_parameters():
            if parameter.dim() == 2:
                # Layers that write to the residual stream start smaller, one share per write.
                writes = name.endswith(("out.weight", "down.weight"))
                nn.init.normal_(
                    parameter, std=0.02 / (math.sqrt(2 * config.layers) if writes else 1)
                )

    def forward(self, ids: Tensor, cache: list[list[Tensor]] | None = None) -> Tensor:
        start = cache[0][0].shape[2] if cache and cache[0] else 0
        end = start + ids.shape[1]
        if end > self.config.context:
            raise ValueError(f"{end} tokens don't fit a context of {self.config.context}")
        x = self.embed(ids)
        for i, block in enumerate(self.blocks):
            x = block(x, self.cos[start:end], self.sin[start:end], cache[i] if cache else None)
        # The output layer shares its weights with the embedding.
        return self.norm(x) @ self.embed.weight.T

    def new_cache(self) -> list[list[Tensor]]:
        return [[] for _ in self.blocks]
