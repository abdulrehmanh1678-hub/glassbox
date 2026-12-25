"""What the documents are about, in a file beside them, so that no prompt has to be edited."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILE = "glassbox.toml"


@dataclass(frozen=True)
class Starter:
    question: str
    mode: str = "rag"  # rag or agent
    why: str = ""


@dataclass(frozen=True)
class Profile:
    title: str = "Ask your documents"
    intro: str = "Every step between your question and the answer shows up beside it."
    # Finishes sentences in the prompts, such as "You answer questions from excerpts of ...".
    name: str = "a collection of documents"
    # Below this reranker score, a passage has nothing to do with the question.
    min_score: float = -9.5
    starters: tuple[Starter, ...] = ()

    @classmethod
    def load(cls, folder: Path) -> Profile:
        path = folder / FILE
        if not path.exists():
            return cls()
        try:
            raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8-sig"))
            starters = tuple(Starter(**s) for s in raw.pop("starters", []))
            return cls(**raw, starters=starters)
        except (tomllib.TOMLDecodeError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
