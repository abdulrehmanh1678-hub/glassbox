"""Tracing: what ran, for how long, and what it saw.

A trace is passed from stage to stage on purpose, instead of living in a context
variable. Generators that a web server resumes on different threads lose context variables.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Span:
    name: str
    start: float
    depth: int
    end: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def as_dict(self, origin: float = 0.0) -> dict[str, Any]:
        return {
            "name": self.name,
            "depth": self.depth,
            "start_ms": round((self.start - origin) * 1000, 1),
            "ms": round((self.end - self.start) * 1000, 1),
            "attrs": self.attrs,
            "error": self.error,
        }


class Trace:
    """The spans of one request, in the order they started."""

    def __init__(self, kind: str, title: str, on_span: Callable[[Span], None] | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.title = title
        self.created = time.time()
        self.origin = time.perf_counter()
        self.spans: list[Span] = []
        self._depth = 0
        self._on_span = on_span

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        span = Span(name, time.perf_counter(), self._depth, attrs=attrs)
        self.spans.append(span)
        self._depth += 1
        try:
            yield span
        except Exception as error:
            span.error = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._depth -= 1
            span.end = time.perf_counter()
            if self._on_span:
                self._on_span(span)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "created": self.created,
            "ms": round(max((s.end - self.origin for s in self.spans), default=0) * 1000, 1),
            "input_tokens": sum(s.attrs.get("input_tokens", 0) for s in self.spans),
            "output_tokens": sum(s.attrs.get("output_tokens", 0) for s in self.spans),
            "spans": [s.as_dict(self.origin) for s in self.spans],
        }


class TraceStore:
    """Keeps the most recent traces in SQLite."""

    def __init__(self, path: Path | str, keep: int = 500):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._keep = keep
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, created REAL, body TEXT)"
        )

    def save(self, trace: Trace) -> None:
        body = trace.as_dict()
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO traces VALUES (?, ?, ?)",
                (trace.id, trace.created, json.dumps(body, default=str)),
            )
            self._db.execute(
                "DELETE FROM traces WHERE id NOT IN "
                "(SELECT id FROM traces ORDER BY created DESC LIMIT ?)",
                (self._keep,),
            )

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM traces ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        bodies = [json.loads(row[0]) for row in rows]
        for body in bodies:
            body["steps"] = len(body.pop("spans"))
        return bodies

    def get(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM traces WHERE id = ?", (trace_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        self._db.close()
