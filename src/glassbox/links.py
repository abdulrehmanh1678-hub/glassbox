"""Following a name to the place that explains it.

"The fire team is led by the head mechanic" says who leads it, but not by name. The name is in
another document, which shares no other word with the question, so one search doesn't connect
the two. This does: table rows, headings and "X is the Y" sentences each explain a name, and a
passage that uses such a name is linked to its explanation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from .embed import Reranker
from .text import sentences
from .types import Chunk, Hit

_TOKEN = re.compile(r"[^\W_]+(?:[.,]\d+)*")
_ROW = re.compile(r"[^:;\n]+: [^;\n]+(?:; [^:;\n]+: [^;\n]*)+")
_IS_THE = re.compile(
    r"^(?P<who>[A-Z]\w+(?: [A-Z]\w+)+)?.*?"
    r"\bis the (?P<what>(?:[a-z]+ ){1,2}[a-z]+)(?=[.,;]| and\b|$)"
)
_LONGEST = 5  # words in a name
# Chosen on the practice questions. A chain has to be about the question, a second one has to be
# nearly as good as the first, and the explanation has to add something. A table row has to gain
# more, because it explains itself: "Doctor; Farah Nasser; Deputy: Jonas Pike" answers most
# questions about the doctor without looking up Jonas Pike.
FLOOR, GAP, GAIN, ROW_GAIN = 0.0, 3.0, 0.3, 3.0


@dataclass(frozen=True)
class Entry:
    """Where a name is explained."""

    name: str
    text: str
    chunk: Chunk


@dataclass(frozen=True)
class Link:
    """A passage that uses a name, and the entry for that name."""

    entry: Entry
    sentence: str
    source: Chunk
    score: float = 0.0

    def as_dict(self) -> dict[str, str]:
        return {"name": self.entry.name, "from": self.sentence, "to": self.entry.text}


class Entries:
    def __init__(self, chunks: Iterable[Chunk]):
        self._found: dict[tuple[str, ...], tuple[int, Entry]] = {}
        for chunk in chunks:
            self._read(chunk)

    def __len__(self) -> int:
        return len(self._found)

    def _read(self, chunk: Chunk) -> None:
        lines = chunk.text.splitlines()
        if len(chunk.path) > 1 and not _ROW.fullmatch(lines[0]):
            self._add(chunk.path[-1], chunk.text, chunk, 1)
        for line in lines:
            if _ROW.fullmatch(line):
                for column, cell in enumerate(line.split("; ")):
                    value = cell.partition(": ")[2]
                    # The first column names the row. Elsewhere, only names of people and places.
                    if column == 0 or re.fullmatch(r"[A-Z]\w+(?: [A-Z]\w+)+", value):
                        self._add(value, line, chunk, column)
        said = [s for s in sentences(chunk.text) if not _ROW.fullmatch(s)]
        for i, sentence in enumerate(said):
            if match := _IS_THE.match(sentence):
                # "He is also the ..." needs the sentence before it.
                text = sentence if match["who"] else " ".join(said[max(0, i - 1) : i + 1])
                self._add(match["what"], text, chunk, 1)
                if match["who"]:
                    self._add(match["who"], text, chunk, 1)

    def _add(self, name: str, text: str, chunk: Chunk, rank: int) -> None:
        words = _TOKEN.findall(re.sub(r"^(?:the|a|an) ", "", name.strip(), flags=re.IGNORECASE))
        if not 1 <= len(words) <= _LONGEST or not any(w[0].isalpha() for w in words):
            return
        # One word on its own only counts as a name with its capital: "Mule", not "mule".
        key = tuple(w.lower() for w in words) if len(words) > 1 else tuple(words)
        if key not in self._found or rank < self._found[key][0]:
            self._found[key] = (rank, Entry(" ".join(words), text, chunk))

    def used_in(self, text: str) -> list[Entry]:
        """The entries for the names in a text, longest names first at each place."""
        words = _TOKEN.findall(text)
        lowered = [w.lower() for w in words]
        found: list[Entry] = []
        i = 0
        while i < len(words):
            for size in range(min(_LONGEST, len(words) - i), 0, -1):
                key = tuple(lowered[i : i + size]) if size > 1 else (words[i],)
                if key in self._found:
                    entry = self._found[key][1]
                    if entry not in found:
                        found.append(entry)
                    i += size - 1
                    break
            i += 1
        return found


def follow(
    question: str, hits: Sequence[Hit], entries: Entries, reranker: Reranker | None, limit: int
) -> list[Link]:
    """The links worth taking from these passages, best first.

    A link is scored as a chain: does the passage answer the question better when it is read
    together with the explanation? Most names in a passage have nothing to do with the question,
    and this is what leaves them out.
    """
    chains: dict[str, Link] = {}
    for hit in hits:
        for sentence in sentences(hit.chunk.text):
            for entry in entries.used_in(sentence):
                if entry.text not in sentence and sentence not in entry.text:
                    chains.setdefault(
                        sentence + entry.text, Link(entry, sentence, hit.chunk, -len(chains))
                    )
    links = list(chains.values())
    if not reranker or not links:
        return links[:limit]
    scores = reranker.scores(
        question, [*(f"{k.sentence}\n{k.entry.text}" for k in links), *(k.sentence for k in links)]
    )
    best: dict[str, Link] = {}
    for link, chain, alone in zip(links, scores, scores[len(links) :], strict=False):
        text = link.entry.text
        needed = ROW_GAIN if _ROW.fullmatch(link.sentence) else GAIN
        if chain - alone > needed and (text not in best or chain > best[text].score):
            best[text] = replace(link, score=chain)
    ranked = sorted(best.values(), key=lambda k: -k.score)
    return [k for k in ranked if k.score > max(FLOOR, ranked[0].score - GAP)][:limit]
