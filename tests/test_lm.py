"""The tokenizer and the NumPy model. Needs no PyTorch."""

from itertools import pairwise

import numpy as np
import pytest

from glassbox.lm.bpe import Tokenizer
from glassbox.lm.infer import filter_probabilities, quantize

TEXT = "the cat sat on the mat. the cat ate the rat. " * 20


def test_tokenizer_round_trips_any_text():
    tokenizer = Tokenizer.train(TEXT, 300)
    for text in (TEXT, "", "  two  spaces\n\n\ttab ", "naïve café 東京 🙂", "x_1 = 3.14; # ok"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_tokenizer_learns_common_words():
    tokenizer = Tokenizer.train(TEXT, 300)
    assert len(tokenizer.encode(" the")) == 1
    assert len(tokenizer.encode(TEXT)) < len(TEXT) / 2


def test_fast_training_matches_the_plain_algorithm():
    """The trainer updates counts in place. Recounting everything must give the same merges."""
    from collections import Counter

    from glassbox.lm.bpe import _PIECES, _merge

    text = "low lower lowest newer newest wider aaaa aaa banana bandana " * 3
    words = [list(w.encode()) for w in _PIECES.findall(text)]
    expected = []
    for new in range(256, 280):
        pairs = Counter(p for w in words for p in pairwise(w))
        best = max(pairs, key=lambda p: (pairs[p], p))
        expected.append(best)
        words = [_merge(w, best, new) for w in words]
    assert Tokenizer.train(text, 280).merges == expected


def test_quantizing_keeps_weights_within_half_a_step():
    weights = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    small, scale = quantize(weights)
    assert small.dtype == np.int8
    assert np.all(np.abs(small * scale - weights) <= scale / 2 + 1e-6)


def test_sampling_filters():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    assert filter_probabilities(logits, temperature=0).tolist() == [1, 0, 0, 0]
    assert np.count_nonzero(filter_probabilities(logits, top_k=2)) == 2
    # 0.5 alone doesn't reach 0.6, so the token that crosses the line stays.
    assert filter_probabilities(logits, top_p=0.6) == pytest.approx([0.625, 0.375, 0, 0])
    hot, cold = (filter_probabilities(logits, temperature=t)[0] for t in (2.0, 0.5))
    assert hot < 0.5 < cold
