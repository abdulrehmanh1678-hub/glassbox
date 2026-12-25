"""Small text helpers used by search, checks and evals."""

from __future__ import annotations

import re
from functools import lru_cache

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    """Strip common English endings. Crude, but the same on both sides of a search."""
    if len(word) <= 3 or word[0].isdigit():
        return word
    for ending, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + replacement
            break
    else:
        if word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]
    return word


def terms(text: str, keep_stopwords: bool = False) -> list[str]:
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    return [stem(w.replace(",", "")) for w in words if keep_stopwords or w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def numbers(text: str) -> set[str]:
    """Numbers in a text, written one way: "1,150" and "1150.0" are the same."""
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    found = set()
    for match in _NUMBER.findall(text):
        value = float(match.replace(",", ""))
        found.add(f"{abs(value):g}" if abs(value) < 1e6 else str(int(abs(value))))
    return found


_SPELLED = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "  # noqa: SIM905
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        map(str, range(21)),
        strict=True,
    )
)


def spelled_numbers(text: str) -> set[str]:
    """Numbers written as words, as digits. An answer may say 3 where its source says three."""
    return {_SPELLED[word] for word in _WORD.findall(text.lower()) if word in _SPELLED}


def estimate_tokens(text: str) -> int:
    """Rough size of a text in tokens, for budgets. Providers report the real number later."""
    return max(1, round(len(text) / 3.8))
