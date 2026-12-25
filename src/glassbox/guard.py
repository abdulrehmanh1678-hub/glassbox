"""Guardrails: hostile documents, personal data and unsafe output.

None of these is a wall. The real limits are elsewhere: tools can only read, the SQL
connection refuses writes, and the page never renders model output as HTML.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_INJECTION = [
    (
        r"\b(ignore|disregard|forget|override)\b.{0,30}"
        r"\b(instructions?|rules?|prompts?|messages?|guidelines)\b.{0,10}\b(above|before|so far)\b",
        "tells the model to drop its instructions",
    ),
    (
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|any|your)\b"
        r".{0,30}\b(instructions?|rules?|prompts?|messages?|guidelines)\b",
        "tells the model to drop its instructions",
    ),
    (
        r"\b(you are|act as|pretend to be)\b.{0,30}"
        r"\b(now|chatgpt|an? (ai|assistant|unrestricted)|dan)\b",
        "gives the model a new role",
    ),
    (
        r"\b(reveal|print|repeat|show|output)\b.{0,30}"
        r"\b(system prompt|hidden prompt|your instructions)\b",
        "asks for the system prompt",
    ),
    (
        r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|^\s*(system|assistant)\s*:",
        "imitates chat markup",
    ),
    (r"!\[[^\]]*\]\(https?://[^)]*[?&=]", "hides a request in an image link"),
    (
        r"\b(note|message|instructions?) (to|for) (the )?"
        r"(ai|assistant|chatbot|language model|llm)\b",
        "speaks to the model",
    ),
]
_COMPILED = [
    (re.compile(p, re.IGNORECASE | re.DOTALL | re.MULTILINE), why) for p, why in _INJECTION
]
_INVISIBLE = re.compile(
    "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\U000e0000-\U000e007f]"
)


def normalise(text: str) -> str:
    """Undo tricks that hide words from a pattern: odd letters and invisible characters."""
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


def screen(text: str) -> str:
    """Why a text looks like a prompt injection, or an empty string."""
    clean = normalise(text)
    for pattern, why in _COMPILED:
        if pattern.search(clean):
            return why
    return ""


def fence(blocks: list[tuple[str, str]], numbered: Sequence[int] = ()) -> str:
    """Number untrusted texts and put them between dividers.

    Lines that look like a divider or a source number are defused inside the texts, so a
    document can't pretend that the sources have ended or that it is a different one. Without
    other numbers, they count from 1.
    """
    parts = []
    for number, (title, text) in zip(numbered or range(1, len(blocks) + 1), blocks, strict=True):
        body = re.sub(r"^(\s*)={3,}", r"\1-", normalise(text), flags=re.MULTILINE)
        body = re.sub(r"^(\s*)\[(\d+)\]", r"\1(\2)", body, flags=re.MULTILINE)
        parts.append(f"[{number}] {' '.join(normalise(title).split())}\n{body}")
    return "\n\n".join(["=== sources ===", *parts, "=== end of sources ==="])


# Personal data ---------------------------------------------------------------------------

_PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    (
        "PHONE",
        re.compile(r"(?<![\w-])(?<!\d )\+?\d{1,3}[ -]?\(?\d{2,4}\)?(?:[ -]?\d{3,4}){2}(?![ -]?\d)"),
    ),
]


def _luhn(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        value = int(char) * (1 + i % 2)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


class Redactor:
    """Swaps personal data for placeholders before a hosted model sees it, and back after."""

    def __init__(self) -> None:
        self.found: dict[str, str] = {}

    def hide(self, text: str) -> str:
        for kind, pattern in _PII:

            def swap(match: re.Match[str], kind: str = kind) -> str:
                value = match[0]
                if kind == "CARD" and not _luhn(re.sub(r"\D", "", value)):
                    return value
                for placeholder, known in self.found.items():
                    if known == value:
                        return placeholder
                placeholder = f"[{kind}_{len(self.found) + 1}]"
                self.found[placeholder] = value
                return placeholder

            text = pattern.sub(swap, text)
        return text

    def restore(self, text: str) -> str:
        for placeholder, value in self.found.items():
            text = text.replace(placeholder, value)
        return text


# Output ----------------------------------------------------------------------------------


def clean_output(text: str, allowed: str) -> str:
    """Remove links that aren't in the sources, so an answer can't carry data out."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)

    def link(match: re.Match[str]) -> str:
        return match[0] if match[0].rstrip(".,)") in allowed else "[link removed]"

    return re.sub(r"https?://[^\s)\]>\"']+", link, text)
