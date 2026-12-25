"""Retrieval: from a question to a short list of passages worth reading."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from .embed import Embedder, Reranker
from .index import maximal_marginal_relevance, reciprocal_rank_fusion
from .llm import LLM, drain, structured, traced
from .store import Snapshot
from .trace import Trace
from .types import Hit, Message


@dataclass(frozen=True)
class RetrievalConfig:
    keywords: bool = True
    vectors: bool = True
    expand: str = "none"  # none, multi (several wordings) or hyde (an imagined answer)
    rerank: bool = True
    diversity: float = 0.0  # share of the choice given to being different, 0 to 1
    skip_superseded: bool = True
    candidates: int = 20
    top_k: int = 4


class Wordings(BaseModel):
    queries: list[str] = Field(description="Three search queries", max_length=4)


def expand_query(
    question: str, mode: str, llm: LLM | None, trace: Trace, name: str = "a collection of documents"
) -> tuple[list[str], str | None]:
    """More ways to find the same answer: extra search texts, and a text to embed."""
    if mode == "none" or llm is None:
        return [question], None
    if mode == "multi":
        prompt = (
            "Write three short search queries that would find the answer to this question in "
            f"{name}. Use different words in each.\n\nQuestion: {question}"
        )
        reply = structured(trace, "expand query", llm, [Message("user", prompt)], Wordings, 120)
        extra = [q for q in (reply.queries if reply else []) if q.strip()]
        return [question, *extra[:3]], None
    if mode == "hyde":
        prompt = (
            f"Write one or two sentences, as they might appear in {name}, that answer "
            f"this question. Invent the details.\n\nQuestion: {question}"
        )
        messages = [Message("user", prompt)]
        return [question], drain(traced(trace, "imagine answer", llm, messages, max_tokens=80)).text
    raise ValueError(f"unknown expansion: {mode}")


def retrieve(
    question: str,
    base: Snapshot,
    embedder: Embedder,
    reranker: Reranker | None,
    config: RetrievalConfig,
    trace: Trace,
    llm: LLM | None = None,
    name: str = "a collection of documents",
) -> list[Hit]:
    """Search wide with cheap methods, merge, then let a careful model pick the best few."""
    queries, imagined = expand_query(question, config.expand, llm, trace, name)
    usable = {
        i
        for i, c in enumerate(base.chunks)
        if not c.quarantined and not (config.skip_superseded and c.superseded)
    }
    # Filtering happens after the search, so ask for enough to fill the list anyway.
    wide = config.candidates + len(base.chunks) - len(usable)
    rankings: list[list[int]] = []
    found: dict[int, dict[str, float]] = {}

    def keep(results: Sequence[tuple[int, float]], stage: str) -> int:
        kept = [(i, s) for i, s in results if i in usable][: config.candidates]
        for i, score in kept:
            stages = found.setdefault(i, {})
            stages[stage] = max(score, stages.get(stage, -1e9))
        rankings.append([i for i, _ in kept])
        return len(kept)

    if config.keywords:
        with trace.span("keyword search") as span:
            span.set(found=[keep(base.bm25.search(q, wide), "keywords") for q in queries])
    if config.vectors:
        with trace.span("vector search", model=embedder.name) as span:
            vectors = [embedder.query(q) for q in queries]
            if imagined:
                vectors.append(embedder.documents([imagined])[0])
            span.set(found=[keep(base.dense.search(v, wide), "vectors") for v in vectors])

    with trace.span("fuse rankings") as span:
        fused = reciprocal_rank_fusion(rankings)[: config.candidates]
        hits = [Hit(base.chunks[i], s, {**found[i], "fused": s}) for i, s in fused]
        order = [i for i, _ in fused]
        span.set(rankings=len(rankings), kept=len(hits))

    if config.rerank and reranker and hits:
        with trace.span("rerank", model=reranker.name, passages=len(hits)):
            scores = reranker.scores(question, [h.chunk.indexed_text for h in hits])
            for hit, score in zip(hits, scores, strict=True):
                hit.score = hit.stages["rerank"] = score
            ranked = sorted(range(len(hits)), key=lambda n: -hits[n].score)
            hits = [hits[n] for n in ranked]
            order = [order[n] for n in ranked]

    if config.diversity and len(hits) > config.top_k:
        with trace.span("diversify"):
            values = np.array([h.score for h in hits])
            spread = np.ptp(values) or 1.0
            picked = maximal_marginal_relevance(
                ((values - values.min()) / spread).tolist(),
                base.vectors[order],
                config.top_k,
                1 - config.diversity,
            )
            hits = [hits[n] for n in picked]
    return hits[: config.top_k]
