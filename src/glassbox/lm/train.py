"""Train the small model on Shakespeare, then adapt it to Alice in Wonderland with LoRA.

python -m glassbox.lm.train --out models/tiny
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .bpe import Tokenizer
from .infer import TinyLM
from .lora import add_lora, merge_lora
from .model import GPT, ModelConfig

SHAKESPEARE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
ALICE = "https://www.gutenberg.org/cache/epub/11/pg11.txt"


def fetch(url: str, folder: Path) -> str:
    path = folder / (hashlib.sha256(url.encode()).hexdigest()[:12] + ".txt")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "glassbox-trainer"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    body = re.search(r"\*\*\* START OF.*?\*\*\*(.*)\*\*\* END OF", text, re.DOTALL)
    return (body[1] if body else text).strip()


def split(text: str) -> tuple[str, str, str]:
    """90% to train on, 5% to choose the best step on, and 5% that only the report sees."""
    a, b = int(len(text) * 0.9), int(len(text) * 0.95)
    return text[:a], text[a:b], text[b:]


def batch(
    data: Tensor, size: int, context: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    starts = torch.randint(len(data) - context - 1, (size,), generator=generator)
    windows = torch.stack([data[s : s + context + 1] for s in starts])
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: Tensor, context: int) -> float:
    """Loss over all of `data`, in windows that don't overlap."""
    model.eval()
    count = (len(data) - 1) // context
    x = data[: count * context].view(count, context)
    y = data[1 : count * context + 1].view(count, context)
    total = sum(
        F.cross_entropy(
            model(x[i : i + 64]).flatten(0, 1), y[i : i + 64].flatten(), reduction="sum"
        ).item()
        for i in range(0, count, 64)
    )
    model.train()
    return total / (count * context)


def fit(
    model: torch.nn.Module,
    parameters: list[torch.nn.Parameter],
    train: Tensor,
    held_out: Tensor,
    context: int,
    steps: int,
    rate: float,
    size: int = 32,
    every: int = 250,
    seed: int = 0,
) -> list[dict[str, float]]:
    """AdamW with warm-up, cosine decay and gradient clipping. Keeps the best weights."""
    generator = torch.Generator().manual_seed(seed)
    groups = [
        {"params": [p for p in parameters if p.dim() == 2], "weight_decay": 0.1},
        {"params": [p for p in parameters if p.dim() != 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=rate, betas=(0.9, 0.95))
    warmup = max(1, steps // 20)
    history: list[dict[str, float]] = []
    best, best_state = math.inf, None
    began = time.perf_counter()
    model.train()
    for step in range(steps + 1):
        if step % every == 0 or step == steps:
            loss = evaluate(model, held_out, context)
            history.append({"step": step, "held_out": round(loss, 4)})
            print(
                f"step {step:5d}  held-out loss {loss:.3f}  {time.perf_counter() - began:.0f} s",
                flush=True,
            )
            if loss < best:
                best = loss
                best_state = copy.deepcopy(model.state_dict())
        if step == steps:
            break
        progress = max(0.0, (step - warmup) / max(1, steps - warmup))
        scale = (
            (step + 1) / warmup
            if step < warmup
            else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
        )
        for group in optimizer.param_groups:
            group["lr"] = rate * scale
        x, y = batch(train, size, context, generator)
        loss_now = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss_now.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    if best_state:
        model.load_state_dict(best_state)
    return history


def export(model: GPT, tokenizer: Tokenizer, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    TinyLM.save_weights(folder / "weights.npz", weights)
    (folder / "config.json").write_text(
        json.dumps(model.config.as_dict(), indent=1), encoding="utf-8"
    )
    tokenizer.save(folder / "tokenizer.json")


def load_exported(folder: Path) -> tuple[GPT, Tokenizer]:
    """The saved model, with its int8 weights, ready to train again."""
    small = TinyLM.load(folder)
    model = GPT(ModelConfig(**small.config))
    model.load_state_dict({name: torch.from_numpy(w) for name, w in small.w.items()})
    return model, small.tokenizer


def train_base(folder: Path, data: Path, steps: int) -> dict[str, object]:
    train_text, check_text, test_text = split(fetch(SHAKESPEARE, data))
    tokenizer = Tokenizer.train(train_text, 1024)
    train, check, test = (
        torch.tensor(tokenizer.encode(part)) for part in (train_text, check_text, test_text)
    )
    model = GPT(ModelConfig(vocab=tokenizer.size))
    context = model.config.context
    size = sum(p.numel() for p in model.parameters())
    print(f"{size:,} parameters, {len(train):,} training tokens", flush=True)
    history = fit(model, list(model.parameters()), train, check, context, steps, 1e-3)
    export(model, tokenizer, folder)
    return {
        "parameters": size,
        "train_tokens": len(train),
        "characters_per_token": round(len(test_text) / len(test), 2),
        "history": history,
        "test_loss_float32": round(evaluate(model, test, context), 4),
        "test_loss_int8": round(evaluate(load_exported(folder)[0], test, context), 4),
    }


def adapt(base: Path, folder: Path, data: Path, steps: int) -> dict[str, object]:
    """Teach the finished model a second author by training a few small matrices."""
    model, tokenizer = load_exported(base)
    context = model.config.context
    # Shakespeare's text has only straight quotes. Unknown characters would make the
    # starting point look worse than it is, and so flatter the result.
    alice = fetch(ALICE, data).translate(str.maketrans("\u2018\u2019\u201c\u201d\u2014", "''\"\"-"))
    train, check, test = (torch.tensor(tokenizer.encode(part)) for part in split(alice))
    shakespeare = torch.tensor(tokenizer.encode(split(fetch(SHAKESPEARE, data))[2]))
    before = evaluate(model, test, context)
    trainable = add_lora(model)
    fit(model, trainable, train, check, context, steps, 3e-3, every=125)
    merge_lora(model)
    export(model, tokenizer, folder)
    return {
        "trainable": sum(p.numel() for p in trainable),
        "alice_loss_before": round(before, 4),
        "alice_loss_after": round(evaluate(model, test, context), 4),
        "shakespeare_loss_after": round(evaluate(model, shakespeare, context), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models/tiny"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--lora-steps", type=int, default=250)
    parser.add_argument("--only-lora", action="store_true", help="keep the base model as it is")
    args = parser.parse_args()
    torch.manual_seed(0)
    path = args.out / "report.json"
    if args.only_lora:
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = train_base(args.out / "shakespeare", args.data, args.steps)
    report["lora"] = adapt(args.out / "shakespeare", args.out / "alice", args.data, args.lora_steps)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["lora"]))


if __name__ == "__main__":
    main()
