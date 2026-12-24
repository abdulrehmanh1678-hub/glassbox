"""LoRA: adapt a frozen model by training two thin matrices next to some of its layers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        # Starting at zero means the adapted model begins exactly as the original.
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale

    def merged(self) -> nn.Linear:
        """An ordinary layer with the change folded in, so using it costs nothing extra."""
        layer = nn.Linear(self.base.in_features, self.base.out_features, bias=False)
        layer.weight = nn.Parameter(
            self.base.weight.detach() + self.scale * (self.b @ self.a).detach()
        )
        return layer


def add_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16,
    targets: tuple[str, ...] = ("query", "value", "gate", "down"),
) -> list[nn.Parameter]:
    """Freeze a model, wrap the target layers, and return what is left to train."""
    model.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                layer = LoRALinear(child, rank, alpha)
                setattr(module, name, layer)
                trainable += [layer.a, layer.b]
    return trainable


def merge_lora(model: nn.Module) -> None:
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
