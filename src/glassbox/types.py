"""The few data types that every stage shares."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Section:
    """A heading and the text directly under it."""

    path: tuple[str, ...]  # headings from the document title down
    text: str


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    sections: tuple[Section, ...]
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def superseded(self) -> bool:
        return self.meta.get("status") == "superseded"


@dataclass(frozen=True)
class Chunk:
    """A piece of a section: small enough to match precisely."""

    id: str
    doc_id: str
    section: int
    path: tuple[str, ...]
    text: str
    superseded: bool = False
    quarantined: str = ""  # why the screen held this chunk back, or empty

    @property
    def heading(self) -> str:
        return " > ".join(self.path)

    @property
    def indexed_text(self) -> str:
        """What gets searched. The headings say what a bare table row is about."""
        return f"{self.heading}\n{self.text}"


@dataclass
class Hit:
    """A chunk on its way through retrieval, with the score each stage gave it."""

    chunk: Chunk
    score: float
    stages: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # system, user, assistant or tool
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""
    is_error: bool = False
    # The provider's own form of an assistant turn. Claude needs its blocks back unchanged.
    raw: Any = None


@dataclass(frozen=True)
class Piece:
    """A piece of a reply, how likely the model found it, and what else it considered."""

    text: str
    p: float
    others: tuple[tuple[str, float], ...] = ()


@dataclass
class Completion:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop: str = "end"  # end, length, tool or refusal
    model: str = ""
    raw: Any = None
    odds: list[Piece] = field(default_factory=list)  # if the provider says
    sent: list[Message] | None = None  # the prompt that left this machine, if it was changed
    seconds: float = 0.0  # only on a recorded reply: how long the model took
