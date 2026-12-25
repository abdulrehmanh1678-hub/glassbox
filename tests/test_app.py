import json

import pytest
from conftest import ROOT, ScriptedLLM, says
from fastapi.testclient import TestClient

from glassbox.app import Glassbox, Settings, create_app
from glassbox.embed import HashEmbedder, OverlapReranker
from glassbox.evals import Question, Report, eval_answers, grade, load_questions
from glassbox.rag import Answer


def make(tmp_path, *replies):
    settings = Settings(ROOT / "corpus", tmp_path / "state", ROOT / "models" / "tiny")
    box = Glassbox(settings, ScriptedLLM(*replies), HashEmbedder(), OverlapReranker())
    box.ingest()
    return box, TestClient(create_app(box), base_url="http://localhost")


def events(response):
    blocks = [b.split("\n", 1) for b in response.text.strip().split("\n\n")]
    return [(kind[7:], json.loads(data[6:])) for kind, data in blocks]


def test_a_question_streams_steps_tokens_and_an_answer(tmp_path):
    box, client = make(
        tmp_path,
        says("The bulk tanks hold 420,000 litres in total.", "bulk tanks hold 420,000 litres"),
    )
    with client:
        got = events(
            client.post("/api/ask", json={"question": "How many litres do the bulk tanks hold?"})
        )
        assert {"span", "token", "answer"} == {kind for kind, _ in got}
        answer = got[-1][1]
        assert answer["verified"] and answer["status"] == "answered"
        trace = client.get(f"/api/traces/{answer['trace_id']}").json()
        assert [s["name"] for s in trace["spans"]][-1] == "check answer"
        assert client.get("/api/traces").json()[0]["id"] == answer["trace_id"]
        assert client.get("/api/traces/none").status_code == 404
    box.close()


def test_agent_mode_and_status(tmp_path):
    box, client = make(
        tmp_path,
        '{"1_facts": "", "2_missing": "", "3_action": "calculate", "4_input": "2+2"}',
        '{"1_facts": "4", "2_missing": "", "3_action": "answer", "4_input": "It is 4."}',
    )
    with client:
        got = events(client.post("/api/ask", json={"question": "2+2?", "mode": "agent"}))
        assert "calculate" in [d["name"] for k, d in got if k == "span"]
        assert got[-1][1]["text"] == "It is 4."
        status = client.get("/api/status").json()
        assert len(status["documents"]) == 13 and status["chunks"] > 40
        old = [d["id"] for d in status["documents"] if d["superseded"]]
        assert old == ["field-travel-policy-2023.md"]
    box.close()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "x", "mode": "root"},
        {"question": "x", "conversation": "../../etc"},
    ],
)
def test_bad_requests_are_refused(tmp_path, body):
    box, client = make(tmp_path)
    assert client.post("/api/ask", json=body).status_code == 422
    box.close()


def test_other_websites_cannot_post_and_the_page_is_locked_down(tmp_path):
    box, client = make(tmp_path, says("They hold 420,000."))
    body = {"question": "How many litres do the bulk tanks hold?"}
    assert (
        client.post("/api/ask", json=body, headers={"Origin": "https://evil.example"}).status_code
        == 403
    )
    assert (
        client.post("/api/ask", json=body, headers={"Origin": "http://localhost"}).status_code
        == 200
    )
    page = client.get("/")
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-cache"
    assert "<script>" not in page.text and "style=" not in page.text
    box.close()


def test_the_lab_runs_the_trained_model(tmp_path):
    if not (ROOT / "models" / "tiny" / "shakespeare" / "weights.npz").exists():
        pytest.skip("not trained yet")
    box, client = make(tmp_path)
    tokens = client.post("/api/lab/tokens", json={"text": "To be, or not to be"}).json()
    assert "".join(tokens["pieces"]) == "To be, or not to be"
    guess = client.post("/api/lab/next", json={"text": "First Citizen", "top_k": 5}).json()
    assert guess["kept"] == 5 and len(guess["attention"]) == 4
    assert guess["top"][0]["piece"] == ":"
    body = {"text": "ROMEO:", "tokens": 20, "seed": 3}
    texts = {client.post("/api/lab/generate", json=body).json()["text"] for _ in range(2)}
    assert len(texts) == 1 and texts != {""}
    assert client.post("/api/lab/next", json={"text": "a", "model": "nope"}).status_code == 404
    box.close()


# Grading ---------------------------------------------------------------------------------


def question(**more):
    return Question("q", "test", more.pop("kind", "direct"), "?", **more)


@pytest.mark.parametrize(
    ("text", "status", "q", "want"),
    [
        ("It holds 420,000 litres.", "answered", question(must=("420,000|420000",)), "right"),
        ("It holds 1420,000 litres.", "answered", question(must=("420,000|420000",)), "wrong"),
        ("Five people.", "answered", question(must=("5|five",)), "right"),
        (
            "It is 25 or 30 knots.",
            "answered",
            question(must=("25",), must_not=("30 knots",)),
            "wrong",
        ),
        ("There are some [5].", "answered", question(must=("5|five",)), "wrong"),
        ("Unknown", "unknown", question(must=("5",)), "abstained"),
        ("Unknown", "unknown", question(kind="unanswerable"), "right"),
        ("It is blue.", "answered", question(kind="unanswerable"), "wrong"),
        ("The sources don't say.", "answered", question(kind="unanswerable"), "right"),
        ("Broken", "error", question(kind="unanswerable"), "error"),
        ("The rate is 13.65.", "answered", question(must=("13.6",)), "wrong"),
    ],
)
def test_grading(text, status, q, want):
    assert grade(q, Answer(text, status)) == want


def test_report_adds_up():
    qs = [question(must=("5",)), question(kind="unanswerable")]
    report = eval_answers(qs, lambda _: Answer("5", "answered"))
    assert isinstance(report, Report) and report.rate() == (1, 2)
    assert "| **all** | 1 of 2 | 1 | 0 | 0 |" in report.table().lower()


def test_the_question_set_is_sound(corpus):
    for split, least in (
        ("practice", 70),
        ("practice-agent", 20),
        ("test", 80),
        ("test-agent", 30),
    ):
        questions = load_questions(ROOT / "eval" / "questions.jsonl", split)
        assert len(questions) >= least and len({q.question for q in questions}) == len(questions)
        for q in questions:
            assert all((corpus / d).exists() for d in q.docs)
            assert q.must or not q.answerable
