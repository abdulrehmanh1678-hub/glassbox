"""What code can verify about an answer, without asking a model.

A quote is in the sources or it isn't. The same goes for numbers, names and citations. The last
check looks at the question instead: one that asks for a name isn't answered by a job title.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import numbers, sentences, spelled_numbers, terms


@dataclass
class Source:
    number: int
    doc_id: str
    title: str
    heading: str
    text: str
    stages: dict[str, float]
    explains: str = ""  # the name that led here, when a link did and not the search


@dataclass
class Check:
    cited: list[int] = field(default_factory=list)
    unknown_citations: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_names: list[str] = field(default_factory=list)
    weak_sentences: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # asked for, and not in the answer
    empty: bool = False  # citations and nothing else
    quote: str = ""
    quote_found: bool = True
    from_tools: list[str] = field(default_factory=list)  # numbers a calculation or query gave

    @property
    def ok(self) -> bool:
        problems = (
            self.empty,
            not (self.cited or self.from_tools),
            not self.quote_found,
            self.unknown_citations,
            self.unsupported_numbers,
            self.unsupported_names,
            self.weak_sentences,
            self.missing,
        )
        return not any(problems)


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUMBER_WORDS = (
    r"\d|\b(?:half|once|twice|every|zero|none|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|\w+ty)\b"
)
# Something in quotation marks, or capital letters that don't just start a sentence.
_NAME = re.compile(
    r"""(?<!\w)['"“‘]([^'"“”‘’]{3,60})['"”’](?!\w)|(?<=[a-z,] )([A-Z][a-z]+(?: [A-Z][a-z]+)*)"""
)
_COLOURS = r"black|white|gr[ae]y|red|orange|yellow|green|blue|purple|pink|brown|silver|gold"
_YEAR = r"\b(?:1[5-9]|20)\d\d\b"
# What a question asks for, how to recognise that, and what an answer then has to contain.
_WANTED = [
    # A person has two names. A thing can have one, but not one that just starts a sentence.
    ("a name", r"\bby name\b|\bnames? of the (?:person|people)\b", r"\b[A-Z]\w+ [A-Z]\w+\b"),
    (
        "a name",
        r"\bwhat(?:'s| is| was) the name of (?!the (?:person|people))",
        r"(?<=[\w,] )['\"“‘]?[A-Z]\w+|^(?!The|This|That|Its?|There)[A-Z]\w+(?: (?:is|was)\b|\W*$)",
    ),
    ("a colour", r"\b(?:what|which) colou?r\b", rf"(?i:\b(?:{_COLOURS})\b)"),
    ("a year", r"\b(?:what|which) year\b", _YEAR),
    (
        "a number",
        r"\bhow (?:many|much|far|fast|deep|long|big|old|warm|cold|high|strong)\b"
        r"|\bwhat (?:temperature|time|speed)\b",
        rf"(?i:{_NUMBER_WORDS})",
    ),
]


_NOT_THERE = re.compile(
    r"(?:\bnot|\bnever|n't)(?: \w+){0,2} "
    r"(?:provided|mentioned|given|stated|specified|listed|named|known)\b"
    r"|(?:\bnot|n't) (?:mention|say|state|specify|provide|give|list)\b"
)
_THE_SOURCES = re.compile(r"\b(?:sources?|excerpts?|documents?|texts?)\b", re.IGNORECASE)


def says_not_there(answer: str, sure: bool = False) -> bool:
    """Does the answer say in words that the sources lack it, whatever box the model ticked?

    "Not mentioned" alone can be about something else, unless another check failed already.
    """
    return bool(_NOT_THERE.search(answer)) and (sure or bool(_THE_SOURCES.search(answer)))


def without_citations(text: str) -> str:
    return _CITATION.sub("", text)


def _in_order(text: str) -> str:
    """The words of a text, so that one text can be looked up in another."""
    return f" {' '.join(terms(text, keep_stopwords=True))} "


def find_quote(quote: str, sources: list[Source]) -> list[int]:
    """The sources that have the quoted lines, or nothing when a line is in none of them.

    The words have to be there in this order. Punctuation and case don't count, and neither does
    a source number or heading that the model copied along with a line.
    """
    texts = {s.number: _in_order(f"{s.heading} {s.text}") for s in sources}
    found: list[int] = []
    for line in quote.splitlines():
        line = re.sub(r"^\s*\[\d+\]", "", line)
        rest = line.partition(": ")[2]  # without a label, unless hardly anything is left
        tries = [line, line.split(" > ")[-1], rest if len(rest.split()) > 2 else ""]
        tries = [t for t in map(_in_order, tries) if t.strip()]
        if not tries:
            continue
        number = next((n for t in tries for n, text in texts.items() if t in text), 0)
        if not number:
            return []
        if number not in found:
            found.append(number)
    return found


def not_given(question: str, answer: str) -> list[str]:
    """Kinds of facts that the question asks for and the answer lacks."""
    plain = without_citations(answer)
    return [
        kind
        for kind, asks, gives in _WANTED
        if re.search(asks, question, re.IGNORECASE) and not re.search(gives, plain)
    ]


def check_answer(text: str, question: str, sources: list[Source]) -> Check:
    """Compare an answer with its sources: do the citations, numbers, names and words match?"""
    check = Check()
    by_number = {s.number: s for s in sources}
    for group in _CITATION.findall(text):
        for number in map(int, group.split(",")):
            known = number in by_number
            target = check.cited if known else check.unknown_citations
            if number not in target:
                target.append(number)
    evidence = "\n".join(f"{by_number[n].heading}\n{by_number[n].text}" for n in check.cited)
    # Repeating a number from the question is fine, but not a year that no source mentions.
    asked = numbers(re.sub(_YEAR, "", question))
    allowed = numbers(evidence) | spelled_numbers(evidence) | asked
    plain = without_citations(text)
    check.empty = not terms(plain, keep_stopwords=True)
    check.unsupported_numbers = sorted(numbers(plain) - allowed)
    known_text = _in_order("\n".join([question, *(f"{s.heading}\n{s.text}" for s in sources)]))
    names = ["".join(found) for found in _NAME.findall(plain)]
    check.unsupported_names = [n for n in names if _in_order(n) not in known_text]
    check.missing = not_given(question, text)
    known_terms = set(terms(evidence)) | set(terms(question))
    for sentence in sentences(plain):
        words = set(terms(sentence))
        if len(words) >= 4 and len(words & known_terms) / len(words) < 0.6:
            check.weak_sentences.append(sentence)
    return check
