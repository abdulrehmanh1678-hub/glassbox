import json
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from conftest import ROOT, ScriptedLLM, says

from glassbox.app import Glassbox, Settings
from glassbox.demo import build, with_recorded_times
from glassbox.embed import HashEmbedder, OverlapReranker
from glassbox.evals import Question
from glassbox.lm.infer import State, TinyLM, filter_probabilities
from glassbox.types import Completion

MODEL = ROOT / "models" / "tiny" / "shakespeare"
node = shutil.which("node")


@pytest.mark.skipif(not node, reason="needs Node")
@pytest.mark.parametrize("text", ["ROMEO:\nBut soft, what light", "naïve ²½ 🙂  x_y 12345\n\n—"])
def test_the_browser_runs_the_same_model(text):
    done = subprocess.run(
        [node, ROOT / "tests" / "tiny.mjs", MODEL, text], capture_output=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    browser = json.loads(done.stdout)
    model, state = TinyLM.load(MODEL), State()
    ids = model.tokenizer.encode(text)
    assert browser["ids"] == ids
    p = filter_probabilities(model.forward(ids[-32:], state)[-1], 0.8, 0, 0.95)
    assert browser["next"]["kept"] == int((p > 0).sum())
    best = [t["p"] for t in browser["next"]["top"]]
    assert np.allclose(best, np.sort(p)[::-1][: len(best)], atol=1e-4)
    for ours, theirs in zip(state.attention, browser["next"]["attention"], strict=True):
        for head, rows in zip(ours, theirs, strict=True):
            for row, looks in zip(head, rows, strict=True):
                assert np.allclose(row[: len(looks)], looks, atol=1e-4)
    assert browser["greedy"] == model.generate(text, 20, temperature=0)
    assert browser["long"] > 100  # longer than the context, so it had to start again


class Recorded(ScriptedLLM):
    """Replies at once, and says it took a second when it was recorded."""

    def stream(self, messages, **options):
        done = yield from super().stream(messages, **options)
        return Completion(done.text, [], 10, 5, "end", self.name, seconds=1.0)


def test_the_demo_needs_no_server(tmp_path):
    tanks = says("They hold 420,000 litres.", "bulk tanks hold 420,000 litres")
    settings = Settings(corpus=ROOT / "corpus", state=tmp_path / "s", models=MODEL.parent)
    llm = Recorded(tanks)
    box = Glassbox(settings, llm, HashEmbedder(), OverlapReranker())
    box.ingest()
    asked = Question(
        "q1", "test", "direct", "How many litres do the bulk tanks hold?", ("420,000",)
    )
    box.profile = replace(box.profile, starters=())
    out = tmp_path / "site"
    assert build(box, {"test": [asked]}, out) == 1
    index = json.loads((out / "recorded" / "index.json").read_text(encoding="utf-8"))
    assert index["status"]["demo"] and index["tests"][0]["rows"][0]["grade"] == "right"
    run = json.loads((out / "recorded" / "q1.json").read_text(encoding="utf-8"))
    assert run["answer"]["verified"] and 1000 <= run["ms"] < 3000
    assert next(s for s in run["spans"] if s["name"] == "generate")["ms"] == 1000
    assert "TinyLM" in (out / "backend.js").read_text(encoding="utf-8")
    assert "Content-Security-Policy" in (out / "index.html").read_text(encoding="utf-8")
    assert (out / "models" / "shakespeare" / "weights.npz").exists()
    box.close()


def test_recorded_times_push_later_steps_back():
    def span(name, start, ms, **attrs):
        return {"name": name, "start_ms": start, "ms": ms, "depth": 0, "attrs": attrs}

    trace = {
        "ms": 30,
        "spans": [span("a", 0, 10), span("b", 10, 5, recorded_ms=905), span("c", 15, 15)],
    }
    done = with_recorded_times(trace)
    assert [(s["start_ms"], s["ms"]) for s in done["spans"]] == [(0, 10), (10, 905), (915, 15)]
    assert done["ms"] == 930
