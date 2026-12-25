"""Puts the parts together, and the web server around them."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Agent
from .cache import SemanticCache
from .embed import CrossEncoder, Embedder, FastEmbedder, Reranker
from .llm import LLM, Claude, Ollama
from .lm.bpe import Tokenizer
from .lm.infer import State, TinyLM, filter_probabilities
from .memory import Memory
from .profile import Profile
from .rag import Event, RagConfig, RagPipeline
from .store import IngestReport, KnowledgeBase
from .tools import Tables, Toolbox
from .trace import TraceStore

STATIC = Path(__file__).parent / "static"


@dataclass(frozen=True)
class Settings:
    corpus: Path = Path("corpus")
    state: Path = Path("state")
    models: Path = Path("models/tiny")
    results: Path = Path("eval/results")
    provider: str = "ollama"
    model: str = ""
    ollama_url: str = "http://127.0.0.1:11434"


def make_llm(settings: Settings) -> LLM:
    if settings.provider == "claude":
        return Claude(settings.model or "claude-opus-5-6")
    if settings.provider == "ollama":
        return Ollama(settings.model or "qwen3:4b-instruct", settings.ollama_url)
    raise ValueError(f"unknown provider {settings.provider!r}: use ollama or claude")


class Glassbox:
    """Every part of the application, wired together."""

    def __init__(
        self,
        settings: Settings,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        settings.state.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.llm = llm or make_llm(settings)
        self.base = KnowledgeBase(settings.state / "knowledge.db", embedder or FastEmbedder())
        reranker = reranker or CrossEncoder()
        self.traces = TraceStore(settings.state / "traces.db")
        self.memory = Memory(settings.state / "memory.db")
        self.profile = Profile.load(settings.corpus)
        tables = Tables(settings.corpus / "data")
        self.toolbox = Toolbox(self.base, reranker, tables, self.profile)
        self.rag = RagPipeline(
            self.base,
            self.llm,
            reranker,
            RagConfig(),
            SemanticCache(),
            self.memory,
            self.traces,
            self.profile,
        )
        self.agent = Agent(self.llm, self.toolbox, self.traces)

    def ingest(self) -> IngestReport:
        return self.base.ingest(self.settings.corpus)

    def close(self) -> None:
        self.base.close()
        self.traces.close()
        self.memory.close()


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["rag", "agent"] = "rag"
    conversation: str = Field(default="", max_length=64, pattern=r"^[\w-]*$")


class LabBody(BaseModel):
    text: str = Field(max_length=2000)
    model: str = Field(default="shakespeare", pattern=r"^[a-z]+$")
    temperature: float = Field(default=0.8, ge=0, le=2)
    top_k: int = Field(default=0, ge=0, le=1024)
    top_p: float = Field(default=1.0, gt=0, le=1)
    tokens: int = Field(default=60, ge=1, le=200)
    seed: int | None = Field(default=None, ge=0)


def _sse(events: Iterator[Event]) -> Iterator[str]:
    for event in events:
        data = event.data.as_dict() if event.kind == "answer" else event.data
        yield f"event: {event.kind}\ndata: {json.dumps(data, default=str)}\n\n"


def describe(box: Glassbox) -> dict[str, Any]:
    """What the page needs to know before the first question."""
    base = box.base.snapshot
    return {
        "model": box.llm.name,
        "hosted": box.llm.hosted,
        "embedder": box.base.embedder.name,
        "version": base.version,
        "chunks": len(base.chunks),
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "superseded": d.superseded,
                "chunks": sum(c.doc_id == d.id for c in base.chunks),
                "quarantined": [
                    c.quarantined for c in base.chunks if c.doc_id == d.id and c.quarantined
                ],
            }
            for d in base.documents.values()
        ],
        "tables": box.toolbox.tables.schema,
        "profile": asdict(box.profile),
        "lab": sorted(p.parent.name for p in box.settings.models.glob("*/weights.npz")),
    }


def create_app(box: Glassbox) -> FastAPI:
    app = FastAPI(title="glassbox", docs_url="/api/docs", redoc_url=None)
    # A laptop runs one local model at a time. A queue is kinder than a crash.
    busy = threading.BoundedSemaphore(4)
    lab: dict[str, TinyLM] = {}

    @app.middleware("http")
    async def protect(request: Request, call_next: Any) -> Response:
        # A page on another site could otherwise use the visitor's browser to ask questions.
        origin = request.headers.get("origin")
        if (
            request.method != "GET"
            and origin
            and re.sub(r"^https?://", "", origin) != request.headers.get("host")
        ):
            return Response("Wrong origin", status_code=403)
        response: Response = await call_next(request)
        if not request.url.path.startswith("/api/docs"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-cache"  # ask first, so an update shows up at once
        return response

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return describe(box)

    @app.post("/api/ask")
    def ask(body: AskBody) -> StreamingResponse:
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Too many questions at once. Try again in a moment.")
        question = body.question.strip()
        events = (
            box.agent.run(question)
            if body.mode == "agent"
            else box.rag.run(question, body.conversation)
        )

        def stream() -> Iterator[str]:
            try:
                yield from _sse(events)
            finally:
                busy.release()

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.delete("/api/conversations/{conversation_id}")
    def forget(conversation_id: str) -> dict[str, bool]:
        box.memory.forget(conversation_id)
        return {"ok": True}

    @app.get("/api/tests")
    def tests() -> list[dict[str, Any]]:
        """The saved results of the last evaluation."""
        files = sorted(box.settings.results.glob("test*.json"))
        return [json.loads(p.read_text(encoding="utf-8")) for p in files]

    @app.get("/api/traces")
    def traces() -> list[dict[str, Any]]:
        return box.traces.recent()

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict[str, Any]:
        found = box.traces.get(trace_id)
        if not found:
            raise HTTPException(404, "No such trace")
        return found

    def tiny(name: str) -> TinyLM:
        if name not in lab:
            folder = box.settings.models / name
            if not (folder / "weights.npz").exists():
                raise HTTPException(404, "Train the model first: python -m glassbox.lm.train")
            lab[name] = TinyLM.load(folder)
        return lab[name]

    @app.post("/api/lab/tokens")
    def tokens(body: LabBody) -> dict[str, Any]:
        tokenizer: Tokenizer = tiny(body.model).tokenizer
        ids = tokenizer.encode(body.text)
        return {"ids": ids, "pieces": [tokenizer.decode([i]) for i in ids]}

    @app.post("/api/lab/next")
    def next_token(body: LabBody) -> dict[str, Any]:
        """What the small model expects next, and where each head is looking."""
        model = tiny(body.model)
        ids = (model.tokenizer.encode(body.text) or [10])[-32:]
        state = State()
        logits = model.forward(ids, state)[-1]
        p = filter_probabilities(logits, body.temperature, body.top_k, body.top_p)
        top = p.argsort()[::-1][:12]
        return {
            "pieces": [model.tokenizer.decode([i]) for i in ids],
            "top": [
                {"piece": model.tokenizer.decode([int(i)]), "p": round(float(p[i]), 4)}
                for i in top
                if p[i] > 0
            ],
            "kept": int((p > 0).sum()),
            "attention": [layer.round(3).tolist() for layer in state.attention],
        }

    @app.post("/api/lab/generate")
    def generate(body: LabBody) -> dict[str, str]:
        model = tiny(body.model)
        return {
            "text": model.generate(
                body.text, body.tokens, body.temperature, body.top_k, body.top_p, body.seed
            )
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app
