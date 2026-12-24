"""Conversation memory: recent turns word for word, older ones as a summary."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLM, drain, traced
from .text import estimate_tokens, numbers, terms
from .trace import Trace
from .types import Message

_POINTERS = {
    "it",
    "its",
    "they",
    "them",
    "their",
    "that",
    "those",
    "this",
    "these",
    "he",
    "she",
    "his",
    "her",
    "him",
    "there",
    "one",
    "ones",
    "same",
    "else",
    "instead",
    "then",
}


@dataclass
class Conversation:
    id: str
    turns: list[tuple[str, str]] = field(default_factory=list)  # question, answer
    summary: str = ""
    summarised: int = 0  # how many turns the summary covers


class Memory:
    def __init__(self, path: Path | str, budget: int = 500):
        self.budget = budget
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, updated REAL, "
            "turns TEXT, summary TEXT, summarised INTEGER)"
        )

    def load(self, conversation_id: str) -> Conversation:
        with self._lock:
            row = self._db.execute(
                "SELECT turns, summary, summarised FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return Conversation(conversation_id)
        return Conversation(
            conversation_id, [(q, a) for q, a in json.loads(row[0])], row[1], row[2]
        )

    def save(self, conversation: Conversation) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO conversations VALUES (?, ?, ?, ?, ?)",
                (
                    conversation.id,
                    time.time(),
                    json.dumps(conversation.turns),
                    conversation.summary,
                    conversation.summarised,
                ),
            )

    def forget(self, conversation_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def compact(self, conversation: Conversation, llm: LLM, trace: Trace) -> None:
        """Fold old turns into the summary once the recent ones outgrow the budget."""
        recent = conversation.turns[conversation.summarised :]
        if len(recent) < 3 or estimate_tokens(_transcript(recent)) <= self.budget:
            return
        old = recent[:-2]
        prompt = (
            "Summarise this conversation in at most 80 words. Keep every name, number and "
            f"decision.\n\nEarlier summary: {conversation.summary or 'none'}\n\n{_transcript(old)}"
        )
        done = drain(
            traced(trace, "summarise history", llm, [Message("user", prompt)], max_tokens=160)
        )
        if done.text.strip():
            conversation.summary = done.text.strip()
            conversation.summarised += len(old)

    def close(self) -> None:
        self._db.close()


def _transcript(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in turns)


def needs_context(question: str) -> bool:
    """Whether a question leans on an earlier one ("and in winter?", "who is his deputy?")."""
    words = question.lower().strip("?!. ").split()
    return (
        len(terms(question)) <= 2
        or words[0] in {"and", "but", "so", "or", "why"}
        or bool(_POINTERS & {w.strip(",.?") for w in words})
        or question.lower().startswith(("what about", "how about"))
    )


def standalone(question: str, conversation: Conversation, llm: LLM, trace: Trace) -> str:
    """Rewrite a follow-up so that it can be searched on its own."""
    if not conversation.turns or not needs_context(question):
        return question
    recent = conversation.turns[max(conversation.summarised, len(conversation.turns) - 2) :]
    history = _transcript([(q, a[:300]) for q, a in recent])
    earlier = f"Earlier: {conversation.summary}\n" if conversation.summary else ""
    prompt = (
        "Rewrite the last question so that it can be understood without the conversation. "
        'Replace words like "it" or "they" with what they stand for. Keep the meaning, and '
        "don't answer it. Reply with the question only.\n\n"
        "Example\nUser: How many seats does the Heron have?\nAssistant: Six.\n"
        "Last question: And how fast is it?\nRewritten: How fast is the Heron?\n\n"
        f"Conversation\n{earlier}"
        f"{history}\nLast question: {question}\nRewritten:"
    )
    done = drain(traced(trace, "rewrite follow-up", llm, [Message("user", prompt)], max_tokens=60))
    rewritten = done.text.strip().splitlines()[0].strip().strip('"') if done.text.strip() else ""
    # A rewrite may add words from the conversation. It may not add numbers of its own.
    known = numbers(history + conversation.summary + question)
    if not rewritten or len(rewritten) > 300 or not numbers(rewritten) <= known:
        return question
    return rewritten
