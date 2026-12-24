import math

import numpy as np
import pytest
from conftest import ScriptedLLM

from glassbox.embed import HashEmbedder, OverlapReranker, unit
from glassbox.evals import ranking_metrics
from glassbox.index import (
    BM25,
    HNSW,
    FlatIndex,
    maximal_marginal_relevance,
    reciprocal_rank_fusion,
)
from glassbox.retrieve import RetrievalConfig, retrieve
from glassbox.text import numbers, sentences, stem, terms
from glassbox.trace import Trace


def test_bm25_matches_the_formula_by_hand():
    index = BM25(["red pump", "red red door today", "blue door"])
    # "red" is in 2 of 3 texts. The average length is 8 / 3.
    idf = math.log(1 + 1.5 / 2.5)
    want = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 4 / (8 / 3)))
    assert dict(index.search("red", 3))[1] == pytest.approx(want)


def test_bm25_prefers_rare_words_and_handles_no_match():
    index = BM25(["the pump is red", "the pump is old", "the pump has a gasket"])
    assert index.search("pump gasket", 3)[0][0] == 2
    assert index.search("zebra", 3) == []
    assert BM25([]).search("pump", 3) == []


def test_flat_index_returns_the_best_in_order():
    vectors = unit(np.array([[1, 0], [1, 1], [0, 1]], dtype=float))
    found = FlatIndex(vectors).search(np.array([1, 0], dtype=np.float32), 10)
    assert [i for i, _ in found] == [0, 1, 2]


def test_hnsw_finds_nearly_all_true_neighbours_and_compares_few():
    rng = np.random.default_rng(0)
    vectors = unit(rng.normal(size=(1500, 16)))
    graph = HNSW(16)
    for v in vectors:
        graph.add(v)
    queries = unit(rng.normal(size=(40, 16)))
    flat = FlatIndex(vectors)
    graph.comparisons = 0
    hits = [
        len({i for i, _ in graph.search(q, 10, ef=80)} & {i for i, _ in flat.search(q, 10)})
        for q in queries
    ]
    assert sum(hits) / 400 > 0.95
    assert graph.comparisons / len(queries) < 750


def test_hnsw_small_cases():
    graph = HNSW(2)
    assert graph.search(np.array([1, 0], dtype=np.float32), 3) == []
    graph.add(np.array([1, 0], dtype=np.float32))
    assert graph.search(np.array([1, 0], dtype=np.float32), 3) == [(0, pytest.approx(1))]


def test_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])
    assert fused[0] == (2, pytest.approx(2 / 62))


def test_diversity_skips_a_repeat():
    vectors = unit(np.array([[1, 0], [1, 0.01], [0, 1]], dtype=float))
    assert maximal_marginal_relevance([1.0, 0.99, 0.6], vectors, 2, 0.5) == [0, 2]
    assert maximal_marginal_relevance([1.0, 0.99, 0.6], vectors, 2, 1.0) == [0, 1]


def test_metrics_by_hand():
    result = ranking_metrics(["x", "a", "a", "b"], {"a", "b"}, 4)
    assert result["recall"] == 1 and result["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert result["ndcg"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / ideal)
    assert ranking_metrics(["x"], {"a"}, 4) == {"recall": 0, "mrr": 0, "ndcg": 0}


def run(base, question, llm=None, **config):
    trace = Trace("test", question)
    settings = RetrievalConfig(**config)
    hits = retrieve(
        question, base.snapshot, HashEmbedder(), OverlapReranker(), settings, trace, llm
    )
    return hits, trace


def test_superseded_documents_stay_out_unless_asked(base):
    question = "How much spare fuel does each field party carry?"
    hits, _ = run(base, question)
    assert "field-travel-policy-2025.md" in {h.chunk.doc_id for h in hits}
    assert not any(h.chunk.superseded for h in hits)
    hits, _ = run(base, question, skip_superseded=False)
    assert any(h.chunk.superseded for h in hits)


def test_every_hit_explains_itself(base):
    hits, trace = run(base, "What is the range of Petrel?")
    assert {"keywords", "vectors", "fused", "rerank"} <= hits[0].stages.keys()
    assert [s.name for s in trace.spans] == [
        "keyword search",
        "vector search",
        "fuse rankings",
        "rerank",
    ]


def test_multi_query_and_hyde_add_searches(base):
    llm = ScriptedLLM('{"queries": ["Petrel seats", "carrier capacity"]}')
    _, trace = run(base, "How many fit in Petrel?", llm, expand="multi")
    assert next(s for s in trace.spans if s.name == "fuse rankings").attrs["rankings"] == 6
    _, trace = run(base, "How many fit in Petrel?", ScriptedLLM("Five seats."), expand="hyde")
    assert next(s for s in trace.spans if s.name == "fuse rankings").attrs["rankings"] == 3


def test_a_bad_expansion_reply_falls_back_to_the_question(base):
    hits, _ = run(base, "How many fit in Petrel?", ScriptedLLM("sorry, no JSON"), expand="multi")
    assert hits


def test_text_helpers():
    assert numbers("1,150 litres, 1150.0 and -20 °C, T-101, v1.2.3") >= {"1150", "20", "101"}
    assert numbers("no digits") == set()
    assert stem("batteries") == stem("battery") and stem("drilling") == stem("drill")
    assert terms("The pumps are running") == [stem("pumps"), stem("running")]
    assert sentences("It is 1.4 km away. Go west.") == ["It is 1.4 km away.", "Go west."]
