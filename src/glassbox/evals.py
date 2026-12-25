"""Evals: measure retrieval without a model, and answers with one.

Grading is done by code wherever a fact can be matched. Questions are split in two: settings
are chosen on `practice`, and results are reported on `test`.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .checks import says_not_there, without_citations
from .embed import Embedder, Reranker
from .links import follow
from .rag import Answer
from .retrieve import RetrievalConfig, retrieve
from .store import Snapshot
from .trace import Trace


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    kind: str
    question: str
    must: tuple[str, ...] = ()  # every entry has to appear; "|" separates alternatives
    must_not: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def load_questions(path: Path, split: str) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if raw["split"] == split:
            for name in ("must", "must_not", "docs"):
                raw[name] = tuple(raw[name])
            questions.append(Question(**raw))
    return questions


# Retrieval -------------------------------------------------------------------------------


def ranking_metrics(ranked: list[str], wanted: set[str], k: int) -> dict[str, float]:
    """Metrics over documents. Only the first time a document appears counts."""
    unique = list(dict.fromkeys(ranked[:k]))
    gains = [1 / math.log2(i + 2) for i, doc in enumerate(unique) if doc in wanted]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(wanted))))
    first = next((i for i, doc in enumerate(ranked[:k], 1) if doc in wanted), None)
    return {
        "recall": len(wanted & set(unique)) / len(wanted),
        "mrr": 1 / first if first else 0.0,
        "ndcg": sum(gains) / ideal,
    }


def eval_retrieval(
    questions: Iterable[Question],
    base: Snapshot,
    embedder: Embedder,
    reranker: Reranker | None,
    config: RetrievalConfig,
    links: int = 0,
) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    count = 0
    for q in questions:
        if not q.docs:
            continue
        hits = retrieve(q.question, base, embedder, reranker, config, Trace("eval", q.id))
        result = ranking_metrics([h.chunk.doc_id for h in hits], set(q.docs), config.top_k)
        # Finding the right document isn't enough: is the fact in the text that was found?
        found = [h.chunk.indexed_text for h in hits]
        if links:
            found += [k.entry.text for k in follow(q.question, hits, base.entries, reranker, links)]
        text = "\n".join(found)
        result["fact"] = float(all(_found(m, text) for m in q.must))
        for name, value in result.items():
            totals[name] += value
        count += 1
    return {name: value / count for name, value in totals.items()} if count else {}


# Answers ---------------------------------------------------------------------------------


def _found(alternatives: str, text: str) -> bool:
    text = text.replace("\u202f", " ").replace("\u2011", "-")
    return any(
        re.search(rf"(?<![\w.]){re.escape(a)}(?![\w]|[.,]\d)", text, re.IGNORECASE)
        for a in alternatives.split("|")
    )


GRADES = ("right", "wrong", "abstained", "error")


def grade(question: Question, answer: Answer) -> str:
    """right, wrong, abstained or error. Declining an unanswerable question is right."""
    if answer.status == "error":
        return "error"
    if answer.status == "unknown" or says_not_there(answer.text):
        return "abstained" if question.answerable else "right"
    if not question.answerable:
        return "wrong"
    said = without_citations(answer.text)  # the 3 in "[3]" is not an answer
    good = all(_found(m, said) for m in question.must)
    return "right" if good and not any(_found(m, said) for m in question.must_not) else "wrong"


@dataclass
class Report:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def rate(self, grade_name: str = "right", **where: Any) -> tuple[int, int]:
        rows = [r for r in self.rows if all(r[k] == v for k, v in where.items())]
        return sum(r["grade"] == grade_name for r in rows), len(rows)

    def table(self) -> str:
        kinds = list(dict.fromkeys(r["kind"] for r in self.rows))
        lines = [
            "| Kind | " + " | ".join(g.capitalize() for g in GRADES) + " |",
            "|---|" + "---|" * len(GRADES),
        ]
        for kind in [*kinds, None]:
            where = {"kind": kind} if kind else {}
            cells = [
                f"{n} of {total}" if g == "right" else str(n)
                for g in GRADES
                for n, total in [self.rate(g, **where)]
            ]
            lines.append(f"| {(kind or '**all**').capitalize()} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


def result_row(q: Question, answer: Answer) -> dict[str, Any]:
    return {
        "id": q.id,
        "kind": q.kind,
        "question": q.question,
        "expected": "; ".join(m.replace("|", " or ") for m in q.must),
        "answer": answer.text,
        "grade": grade(q, answer),
        "status": answer.status,
        "verified": answer.check.ok,
        "doubt": min((p for _, p, _ in answer.words), default=1.0),
    }


def eval_answers(
    questions: Iterable[Question],
    ask: Callable[[str], Answer],
    progress: Callable[[dict[str, Any], Answer], None] = lambda _row, _answer: None,
) -> Report:
    report = Report()
    for q in questions:
        answer = ask(q.question)
        report.rows.append(result_row(q, answer))
        progress(report.rows[-1], answer)
    return report
