"""A copy of the page that needs no server: recorded answers, and the small model in the browser.

The recorded replies are replayed through the real pipeline, so the demo shows the same steps,
checks and sources as the live page. Only the waiting is copied from the recording.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .app import STATIC, Glassbox, describe
from .evals import Question, result_row

POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; base-uri 'none'; form-action 'none'"
)


def with_recorded_times(trace: dict[str, Any]) -> dict[str, Any]:
    """Give each replayed model call the time it took when it was recorded."""
    shift = 0.0
    spans = sorted(trace["spans"], key=lambda s: (s["start_ms"], s["depth"]))
    for span in spans:
        span["start_ms"] = round(span["start_ms"] + shift, 1)
        if recorded := span["attrs"].pop("recorded_ms", 0):
            shift += recorded - span["ms"]
            span["ms"] = recorded
    return {**trace, "ms": round(trace["ms"] + shift, 1), "spans": spans}


def build(box: Glassbox, suites: Mapping[str, Iterable[Question]], out: Path) -> int:
    """Write the site. Returns the number of recorded questions."""
    shutil.copytree(STATIC, out, dirs_exist_ok=True)
    (out / "demo.js").replace(out / "backend.js")
    page = (out / "index.html").read_text(encoding="utf-8")
    policy = f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">'
    page = page.replace('<meta charset="utf-8">', f'<meta charset="utf-8">\n{policy}')
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").touch()  # GitHub Pages would otherwise leave files out
    for weights in box.settings.models.glob("*/weights.npz"):
        shutil.copytree(weights.parent, out / "models" / weights.parent.name, dirs_exist_ok=True)

    recorded = out / "recorded"
    recorded.mkdir(exist_ok=True)
    questions: list[dict[str, str]] = []

    def save(name: str, question: str, mode: str) -> Any:
        answer = box.agent.ask(question) if mode == "agent" else box.rag.ask(question)
        trace = box.traces.get(answer.trace_id)
        if answer.status == "error" or trace is None:
            raise ValueError(f"{question}: {answer.text}")
        run = {**with_recorded_times(trace), "answer": answer.as_dict()}
        (recorded / f"{name}.json").write_text(json.dumps(run, default=str), encoding="utf-8")
        questions.append({"id": name, "question": question, "mode": mode})
        return answer

    tests = []
    for split, asked in suites.items():
        mode = "agent" if split.endswith("agent") else "rag"
        rows = [result_row(q, save(q.id, q.question, mode)) for q in asked]
        tests.append({"split": split, "mode": mode, "model": box.llm.name, "rows": rows})
    done = {q["question"] for q in questions}
    for number, starter in enumerate(box.profile.starters, 1):
        if starter.question not in done:
            save(f"starter-{number}", starter.question, starter.mode)

    status = {**describe(box), "demo": True}
    index = {"status": status, "tests": tests, "questions": questions}
    (recorded / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return len(questions)
