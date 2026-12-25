"""Shared fakes. No test needs a network, a model download or a language model."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from glassbox.embed import HashEmbedder
from glassbox.store import KnowledgeBase
from glassbox.types import Completion, Message, ToolCall

ROOT = Path(__file__).parent.parent


class ScriptedLLM:
    """Plays back a list of replies. A reply is a text, tool calls, or a function of the prompt."""

    def __init__(self, *replies: Any, hosted: bool = False):
        self.name = "scripted"
        self.hosted = hosted
        self.replies = list(replies)
        self.seen: list[list[Message]] = []
        self.options: list[dict[str, Any]] = []

    def stream(self, messages: Sequence[Message], **options: Any):
        self.seen.append(list(messages))
        self.options.append(options)
        if not self.replies:
            raise AssertionError(f"unexpected call: {messages[-1].content[:200]}")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Callable):
            reply = reply(messages)
        if isinstance(reply, list):
            return Completion("", reply, 10, 5, "tool", self.name)
        for word in reply.split(" "):
            yield word + " "
        return Completion(reply, [], 10, 5, "end", self.name)


def says(text: str, quote: str = "", *sources: int, answered: bool = True) -> str:
    """An answer in the shape the pipeline asks for."""
    return json.dumps(
        {
            "1_quote": quote,
            "2_answered": answered,
            "3_answer": text,
            "4_sources": sources or [1],
        }
    )


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"id-{name}", name, arguments)


@pytest.fixture(scope="session")
def corpus() -> Path:
    return ROOT / "corpus"


@pytest.fixture(scope="session")
def base(tmp_path_factory, corpus):
    """The sample handbook. Shared, because no test changes it."""
    base = KnowledgeBase(tmp_path_factory.mktemp("kb") / "kb.db", HashEmbedder())
    base.ingest(corpus)
    yield base
    base.close()
