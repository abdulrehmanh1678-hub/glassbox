"""Language model providers behind one small interface.

`stream` yields text as it arrives and returns a Completion at the end, so callers write
`completion = yield from llm.stream(...)`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Generator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from . import guard
from .trace import Trace
from .types import Completion, Message, Piece, ToolCall

Stream = Generator[str, None, Completion]
Tool = dict[str, Any]  # name, description, parameters (JSON schema)


class LLMError(RuntimeError):
    """The model can't answer right now. The message is safe to show."""


class LLM(Protocol):
    name: str
    hosted: bool  # True when text leaves this machine

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        schema: dict[str, Any] | None = None,
        max_tokens: int = 400,
    ) -> Stream: ...


def _piece(token: dict[str, Any]) -> Piece:
    """One entry of Ollama's `logprobs`. Near certainties don't need their alternatives."""

    def chance(entry: dict[str, Any]) -> float:
        return round(math.exp(entry["logprob"]), 3)

    top = token.get("top_logprobs", [])
    others = [(t["token"], chance(t)) for t in top if t["token"] != token["token"]]
    p = chance(token)
    return Piece(token["token"], p, tuple(o for o in others if p < 0.9 and o[1] >= 0.01))


def drain(stream: Stream) -> Completion:
    """Run a stream to its end and return the completion."""
    while True:
        try:
            next(stream)
        except StopIteration as stop:
            result: Completion = stop.value
            return result


def traced(
    trace: Trace, step: str, llm: LLM, messages: Sequence[Message], **options: Any
) -> Stream:
    """Stream a call inside a span that records the prompt, the reply and the token counts."""
    with trace.span(step, model=llm.name) as span:
        span.set(prompt=[{"role": m.role, "content": m.content} for m in messages])
        completion = yield from llm.stream(messages, **options)
        if completion.sent:  # show what really left this machine
            span.set(prompt=[{"role": m.role, "content": m.content} for m in completion.sent])
        if completion.seconds:
            span.set(recorded_ms=round(completion.seconds * 1000))
        span.set(
            reply=completion.text,
            tool_calls=[{"name": c.name, "arguments": c.arguments} for c in completion.tool_calls],
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            stop=completion.stop,
        )
        return completion


def structured[Model: BaseModel](
    trace: Trace,
    step: str,
    llm: LLM,
    messages: Sequence[Message],
    shape: type[Model],
    max_tokens: int = 200,
) -> Model | None:
    """Ask for JSON that fits a Pydantic model. None when the reply doesn't fit."""
    schema = strict_schema(shape)
    completion = drain(traced(trace, step, llm, messages, schema=schema, max_tokens=max_tokens))
    try:
        return shape.model_validate_json(completion.text)
    except ValidationError:
        return None


def strict_schema(shape: type[BaseModel]) -> dict[str, Any]:
    schema = shape.model_json_schema()
    schema.pop("description", None)  # the docstring is for people
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}))
    return schema


class Private:
    """Keeps personal data on this machine when the model runs somewhere else.

    It hides the data in every prompt and puts it back in the reply, so nothing that calls a
    model has to remember to. A whole conversation goes through at once and in the same order,
    so the same placeholder stands for the same thing each time.
    """

    hosted = True

    def __init__(self, llm: LLM):
        self._llm, self.name = llm, llm.name

    def stream(self, messages: Sequence[Message], **options: Any) -> Stream:
        redactor = guard.Redactor()
        sent = [replace(m, content=redactor.hide(m.content)) for m in messages]
        stream, held = self._llm.stream(sent, **options), ""
        while True:
            try:
                held += next(stream)
            except StopIteration as stop:
                done: Completion = stop.value
                break
            # A placeholder can arrive in pieces. Hold back whatever could be the start of one.
            cut = held.rfind("[")
            cut = len(held) if cut < 0 or "]" in held[cut:] else cut
            if cut:
                yield redactor.restore(held[:cut])
                held = held[cut:]
        if held:
            yield redactor.restore(held)
        calls = [
            replace(c, arguments=json.loads(redactor.restore(json.dumps(c.arguments))))
            for c in done.tool_calls
        ]
        text = redactor.restore(done.text)
        return replace(done, text=text, tool_calls=calls, sent=sent if redactor.found else None)


def private(llm: LLM) -> LLM:
    return Private(llm) if llm.hosted and not isinstance(llm, Private) else llm


class Ollama:
    """A model on this machine, served by Ollama."""

    hosted = False

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", context: int = 4096):
        self.name = model
        self.context = context
        self._http = httpx.Client(base_url=url, timeout=httpx.Timeout(300, connect=3))

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        schema: dict[str, Any] | None = None,
        max_tokens: int = 400,
    ) -> Stream:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": [self._message(m) for m in messages],
            "stream": True,
            "logprobs": True,
            "top_logprobs": 4,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "seed": 1,
                "num_predict": max_tokens,
                "num_ctx": self.context,
            },
        }
        if schema:
            body["format"] = schema
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        text = ""
        calls: list[ToolCall] = []
        odds: list[Piece] = []
        try:
            with self._http.stream("POST", "/api/chat", json=body) as response:
                if response.status_code == 404:
                    raise LLMError(f"Ollama has no {self.name} yet. Run `ollama pull {self.name}`.")
                if response.status_code != 200:
                    response.read()
                    raise LLMError(f"Ollama said: {response.json().get('error', response.text)}")
                for line in response.iter_lines():
                    event = json.loads(line)
                    if event.get("error"):
                        raise LLMError(f"Ollama said: {event['error']}")
                    message = event.get("message", {})
                    for call in message.get("tool_calls") or []:
                        function = call["function"]
                        calls.append(
                            ToolCall(
                                f"call_{len(calls)}",
                                function["name"],
                                function.get("arguments") or {},
                            )
                        )
                    odds += map(_piece, event.get("logprobs") or [])
                    if piece := message.get("content"):
                        text += piece
                        yield piece
                    if event.get("done"):
                        stop = (
                            "tool"
                            if calls
                            else "length"
                            if event.get("done_reason") == "length"
                            else "end"
                        )
                        return Completion(
                            text,
                            calls,
                            event.get("prompt_eval_count", 0),
                            event.get("eval_count", 0),
                            stop,
                            self.name,
                            odds=odds,
                        )
        except httpx.ConnectError as error:
            raise LLMError("Can't reach Ollama. Start it, or run `ollama serve`.") from error
        except httpx.HTTPError as error:
            raise LLMError(f"Ollama failed: {type(error).__name__}") from error
        raise LLMError("Ollama closed the stream early")

    @staticmethod
    def _message(m: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls
            ]
        if m.role == "tool":
            out["tool_name"] = m.tool_name
        return out


class Claude:
    """A Claude model, through the official SDK. Reads its credentials from the environment."""

    hosted = True

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "low", client: Any = None):
        self.name = model
        self.effort = effort
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        schema: dict[str, Any] | None = None,
        max_tokens: int = 400,
    ) -> Stream:
        import anthropic

        output: dict[str, Any] = {"effort": self.effort}
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        request: dict[str, Any] = {
            "model": self.name,
            # Thinking counts towards the limit, so leave room beyond the visible answer.
            "max_tokens": max_tokens + 8000,
            "messages": self._messages(messages),
            "output_config": output,
            "cache_control": {"type": "ephemeral"},
            # A request the model's safety classifier declines goes to another Claude model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        if system:
            request["system"] = system
        if tools:
            request["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
        try:
            with self._client.beta.messages.stream(**request) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except anthropic.AuthenticationError as error:
            raise LLMError("Claude rejected the credentials.") from error
        except anthropic.RateLimitError as error:
            raise LLMError("Claude is rate limited. Try again in a minute.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Claude returned an error ({error.status_code}).") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Can't reach the Claude API.") from error

        reasons = {
            "end_turn": "end",
            "stop_sequence": "end",
            "tool_use": "tool",
            "max_tokens": "length",
            "refusal": "refusal",
        }
        stop = reasons.get(final.stop_reason)
        if stop is None:
            raise LLMError(f"Claude stopped early: {final.stop_reason}")
        content = _after_fallback(final.content)
        usage = final.usage
        return Completion(
            text="".join(b.text for b in content if b.type == "text"),
            # Any other stop can leave a call half written.
            tool_calls=[
                ToolCall(b.id, b.name, dict(b.input)) for b in content if b.type == "tool_use"
            ]
            if stop == "tool"
            else [],
            input_tokens=usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            output_tokens=usage.output_tokens,
            stop=stop,
            model=final.model,
            raw=content,
        )

    @staticmethod
    def _messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                    "is_error": m.is_error,
                }
                # All results of one turn go back in one message.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": m.role, "content": m.raw or m.content})
        return out


def _after_fallback(content: list[Any]) -> list[Any]:
    """Drop the thinking and tool calls of a model that declined and handed over."""
    marks = [i for i, block in enumerate(content) if block.type == "fallback"]
    if not marks:
        return list(content)
    return [b for i, b in enumerate(content) if i >= marks[-1] or b.type in {"text", "fallback"}]


class Cassette:
    """Records a model's replies to a file and plays them back.

    An eval can then run in CI, in seconds and without a model. A changed prompt has a new
    key, so a stale recording fails loudly instead of passing quietly.
    """

    hosted = False

    def __init__(self, path: Path, llm: LLM | None = None, name: str = ""):
        self.path = path
        self._llm = llm
        self.name = llm.name if llm else name
        self.replies: dict[str, dict[str, Any]] = {}
        if path.exists():
            self.read(path)

    def read(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            self.replies[entry["key"]] = entry

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        schema: dict[str, Any] | None = None,
        max_tokens: int = 400,
    ) -> Stream:
        request = [
            self.name,
            max_tokens,
            schema,
            list(tools),
            [[m.role, m.content, [[c.name, c.arguments] for c in m.tool_calls]] for m in messages],
        ]
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]
        entry = self.replies.get(key)
        if entry is None:
            if self._llm is None:
                raise LLMError("No recording for this prompt. Record again with a live model.")
            began = time.perf_counter()
            done = drain(
                self._llm.stream(messages, tools=tools, schema=schema, max_tokens=max_tokens)
            )
            entry = {
                "key": key,
                "text": done.text,
                "stop": done.stop,
                "input": done.input_tokens,
                "output": done.output_tokens,
                "calls": [[c.id, c.name, c.arguments] for c in done.tool_calls],
                "odds": [[o.text, o.p, *([o.others] if o.others else [])] for o in done.odds],
                "seconds": round(time.perf_counter() - began, 2),
            }
            self.replies[key] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        yield entry["text"]
        return Completion(
            entry["text"],
            [ToolCall(*c) for c in entry["calls"]],
            entry["input"],
            entry["output"],
            entry["stop"],
            self.name,
            odds=[
                Piece(text, p, tuple((t, q) for t, q in (others[0] if others else ())))
                for text, p, *others in entry.get("odds", [])
            ],
            seconds=entry.get("seconds", 0.0),
        )
