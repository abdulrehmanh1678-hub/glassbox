"""Providers, against pretend servers that speak the real wire formats."""

import json

import httpx
import pytest
from conftest import ScriptedLLM, call, says
from pydantic import BaseModel

from glassbox.agent import Step
from glassbox.embed import HashEmbedder, OverlapReranker
from glassbox.llm import (
    Cassette,
    Claude,
    LLMError,
    Ollama,
    Private,
    drain,
    private,
    strict_schema,
    structured,
)
from glassbox.rag import Draft, RagPipeline
from glassbox.store import KnowledgeBase
from glassbox.trace import Trace
from glassbox.types import Completion, Message, ToolCall

TOOL = {"name": "add", "description": "Adds", "parameters": {"type": "object", "properties": {}}}


def ollama(*events, status=200, seen=None):
    def reply(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, text="\n".join(json.dumps(e) for e in events))

    llm = Ollama("m")
    llm._http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(reply))
    return llm


def test_ollama_streams_and_counts():
    seen = []
    llm = ollama(
        {"message": {"content": "Hel"}},
        {"message": {"content": "lo"}},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 2,
        },
        seen=seen,
    )
    stream = llm.stream([Message("user", "hi")], schema={"type": "object"}, max_tokens=9)
    assert [next(stream), next(stream)] == ["Hel", "lo"]
    done = drain(stream)
    assert (done.text, done.input_tokens, done.output_tokens, done.stop) == ("Hello", 7, 2, "end")
    assert seen[0]["format"] == {"type": "object"} and seen[0]["options"]["num_predict"] == 9


def test_ollama_tool_calls():
    seen = []
    llm = ollama(
        {
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "add", "arguments": {"a": 1}}}],
            }
        },
        {"message": {}, "done": True},
        seen=seen,
    )
    history = [
        Message("assistant", "", [ToolCall("1", "add", {})]),
        Message("tool", "3", tool_name="add"),
    ]
    done = drain(llm.stream(history, tools=[TOOL]))
    assert done.stop == "tool" and done.tool_calls[0].arguments == {"a": 1}
    assert seen[0]["messages"][1] == {"role": "tool", "content": "3", "tool_name": "add"}


@pytest.mark.parametrize(
    ("llm", "message"),
    [
        (ollama({"error": "model 'm' not found"}, status=404), "Run `ollama pull m`"),
        (ollama({"message": {"content": "a"}}), "closed the stream early"),
        (ollama({"error": "out of memory"}), "out of memory"),
        (Ollama("m", "http://127.0.0.1:9"), "Can't reach Ollama"),
    ],
)
def test_ollama_failures_are_readable(llm, message):
    with pytest.raises(LLMError, match=message):
        drain(llm.stream([Message("user", "hi")]))


def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def claude(blocks, stop="end_turn", status=200, seen=None):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 11, "output_tokens": 1},
            },
        }
    ]
    for i, (block, delta) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": i, "content_block": block})
        if delta:
            events.append({"type": "content_block_delta", "index": i, "delta": delta})
        events.append({"type": "content_block_stop", "index": i})
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]

    def reply(request):
        if seen is not None:
            seen.append((dict(request.headers), json.loads(request.content)))
        if status != 200:
            return httpx2.Response(
                status, json={"type": "error", "error": {"type": "x", "message": "no"}}
            )
        return httpx2.Response(
            200, text=sse(*events), headers={"content-type": "text/event-stream"}
        )

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(reply))
    return Claude(client=anthropic.Anthropic(api_key="test", http_client=http, max_retries=0))


TEXT = ({"type": "text", "text": ""}, {"type": "text_delta", "text": "Hello"})
USE = (
    {"type": "tool_use", "id": "t1", "name": "add", "input": {}},
    {"type": "input_json_delta", "partial_json": '{"a": 1}'},
)


def test_claude_request_and_reply():
    seen = []
    llm = claude([TEXT], seen=seen)
    done = drain(
        llm.stream(
            [Message("system", "Be brief"), Message("user", "hi")], schema={"type": "object"}
        )
    )
    assert (done.text, done.input_tokens, done.output_tokens, done.stop) == ("Hello", 11, 5, "end")
    headers, body = seen[0]
    assert body["system"] == "Be brief" and body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in body and "server-side-fallback" in headers["anthropic-beta"]


def test_claude_tool_turns_go_back_as_blocks():
    seen = []
    llm = claude([USE], "tool_use", seen=seen)
    done = drain(llm.stream([Message("user", "hi")], tools=[TOOL]))
    assert done.tool_calls == [ToolCall("t1", "add", {"a": 1})]
    history = [
        Message("user", "hi"),
        Message("assistant", "", done.tool_calls, raw=done.raw),
        Message("tool", "3", tool_call_id="t1"),
        Message("tool", "bad", tool_call_id="t2", is_error=True),
    ]
    drain(llm.stream(history, tools=[TOOL]))
    sent = seen[1][1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"][0]["id"] == "t1"
    assert [b["is_error"] for b in sent[2]["content"]] == [False, True]


def test_claude_never_runs_a_half_written_call():
    done = drain(claude([USE], "max_tokens").stream([Message("user", "hi")], tools=[TOOL]))
    assert done.stop == "length" and done.tool_calls == []
    assert drain(claude([], "refusal").stream([Message("user", "hi")])).stop == "refusal"


def test_claude_drops_calls_from_a_model_that_handed_over():
    from types import SimpleNamespace as Block

    from glassbox.llm import _after_fallback

    kinds = ["thinking", "text", "tool_use", "fallback", "thinking", "tool_use"]
    kept = [b.type for b in _after_fallback([Block(type=k) for k in kinds])]
    assert kept == ["text", "fallback", "thinking", "tool_use"]


@pytest.mark.parametrize(
    ("status", "message"), [(401, "credentials"), (429, "rate limited"), (500, "500")]
)
def test_claude_failures_are_readable(status, message):
    with pytest.raises(LLMError, match=message):
        drain(claude([], status=status).stream([Message("user", "hi")]))


def test_recordings_replay_and_a_changed_prompt_does_not(tmp_path):
    path = tmp_path / "r.jsonl"
    live = ScriptedLLM("four")
    ask = [Message("user", "2+2?")]
    assert drain(Cassette(path, live).stream(ask)).text == "four"
    replay = Cassette(path, name="scripted")
    assert drain(replay.stream(ask)).text == "four"
    with pytest.raises(LLMError, match="No recording"):
        drain(replay.stream([Message("user", "2+3?")]))


class Shape(BaseModel):
    n: int


def test_structured_replies_are_validated():
    trace = Trace("t", "t")
    llm = ScriptedLLM('{"n": 3}', '{"n": "many"}', "nonsense")
    ask = [Message("user", "?")]
    assert structured(trace, "s", llm, ask, Shape) == Shape(n=3)
    assert structured(trace, "s", llm, ask, Shape) is None
    assert structured(trace, "s", llm, ask, Shape) is None
    assert llm.options[0]["schema"]["additionalProperties"] is False


def test_fields_are_written_in_the_order_the_prompt_asks_for():
    # Newer versions of Ollama sort the fields of a reply by name, so the names have to sort
    # into the order that makes the model think before it answers.
    for shape in (Draft, Step):
        names = strict_schema(shape)["required"]
        assert names == sorted(names) and names[0][0] == "1"


def test_personal_data_is_put_back_even_when_its_placeholder_arrives_in_pieces():
    class InPieces(ScriptedLLM):
        def stream(self, messages, **options):
            self.seen.append(list(messages))
            yield from ["Write to [EM", "AIL_", "1] or [see", " page 2]."]
            tools = [call("search_documents", query="[EMAIL_1]")]
            return Completion("Write to [EMAIL_1].", tools)

    remote = InPieces(hosted=True)
    llm = private(remote)
    pieces, stream = [], llm.stream([Message("user", "Who is ann@example.com?")])
    while True:
        try:
            pieces.append(next(stream))
        except StopIteration as stop:
            done = stop.value
            break
    assert "".join(pieces) == "Write to ann@example.com or [see page 2]."
    assert done.text == "Write to ann@example.com."
    assert done.tool_calls[0].arguments == {"query": "ann@example.com"}
    assert "example.com" not in str(remote.seen) and done.sent[0].content == "Who is [EMAIL_1]?"
    assert private(llm) is llm and private(ScriptedLLM()).__class__ is not Private


def test_documents_are_hidden_from_a_hosted_model_too(tmp_path):
    (tmp_path / "a.md").write_text("# Contact\nWrite to ann@example.com.", encoding="utf-8")
    base = KnowledgeBase(tmp_path / "kb.db", HashEmbedder())
    base.ingest(tmp_path)
    llm = ScriptedLLM(says("[EMAIL_1]", "Write to [EMAIL_1]."), hosted=True)
    answer = RagPipeline(base, llm, OverlapReranker()).ask("Who do I write to for contact?")
    assert "ann@example.com" not in str(llm.seen)
    assert answer.text.startswith("ann@example.com") and answer.check.quote_found
    base.close()
