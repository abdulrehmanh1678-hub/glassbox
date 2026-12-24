"""The PyTorch model: the parts that are easy to get subtly wrong."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from glassbox.lm.bpe import Tokenizer  # noqa: E402
from glassbox.lm.infer import State, TinyLM  # noqa: E402
from glassbox.lm.lora import add_lora, merge_lora  # noqa: E402
from glassbox.lm.model import GPT, ModelConfig  # noqa: E402

CONFIG = ModelConfig(vocab=260, context=32, width=48, layers=2, heads=4, hidden=96, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = GPT(CONFIG).eval()
    with torch.no_grad():  # larger weights, so that mistakes show
        for p in model.parameters():
            if p.dim() == 2:
                p.mul_(5)
    return model


@pytest.fixture
def ids():
    return torch.randint(260, (1, 20), generator=torch.Generator().manual_seed(1))


def test_a_token_never_sees_the_future(model, ids):
    changed = ids.clone()
    changed[0, 12:] = 7
    before, after = model(ids), model(changed)
    assert torch.allclose(before[:, :12], after[:, :12], atol=1e-5)
    assert not torch.allclose(before[:, 12:], after[:, 12:], atol=1e-2)


def test_the_cache_changes_speed_and_not_results(model, ids):
    cache = model.new_cache()
    parts = [model(ids[:, :7], cache), model(ids[:, 7:12], cache)]
    parts += [model(ids[:, i : i + 1], cache) for i in range(12, 20)]
    assert torch.allclose(torch.cat(parts, 1), model(ids), atol=1e-4)


def test_numpy_model_matches_pytorch(model, ids):
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    small = TinyLM(weights, CONFIG.as_dict(), Tokenizer([]))
    want = model(ids)[0].detach().numpy()
    tokens = ids[0].tolist()
    assert np.allclose(small.forward(tokens), want, atol=1e-3)
    state = State()
    steps = np.concatenate([small.forward(tokens[:9], state), small.forward(tokens[9:], state)])
    assert np.allclose(steps, want, atol=1e-3)
    assert np.allclose(state.attention[0].sum(-1), 1, atol=1e-5)


def test_both_losses_agree_even_on_impossible_tokens(model, ids):
    from glassbox.lm.train import evaluate

    with torch.no_grad():
        model.embed.weight[3] = -200 * model.norm.weight  # a token the model has ruled out
        ids[0, 5] = 3
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    small = TinyLM(weights, {**CONFIG.as_dict(), "context": 19}, Tokenizer([]))
    want = evaluate(model, ids[0], 19)
    assert small.loss(ids[0].tolist()) == pytest.approx(want, rel=1e-3)


def test_lora_starts_neutral_trains_little_and_merges_exactly(model, ids):
    original = model(ids).detach()
    total = sum(p.numel() for p in model.parameters())
    trainable = add_lora(model, rank=2)
    assert torch.allclose(model(ids), original, atol=1e-5)
    assert sum(p.numel() for p in trainable) < total / 5
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in trainable}

    with torch.no_grad():
        for p in trainable:
            p.add_(0.05 * torch.randn_like(p))
    adapted = model(ids).detach()
    assert not torch.allclose(adapted, original, atol=1e-2)
    merge_lora(model)
    assert torch.allclose(model(ids), adapted, atol=1e-3)


def test_it_can_learn(ids):
    torch.manual_seed(0)
    model = GPT(CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(80):
        logits = model(ids[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_context_limit_is_an_error(model):
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros(1, 33, dtype=torch.long))
