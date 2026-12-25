"""Tools for the agent and the MCP server. Every one of them can only read."""

from __future__ import annotations

import ast
import csv
import math
import operator
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .checks import Source
from .embed import Reranker
from .links import follow
from .llm import strict_schema
from .profile import Profile
from .rag import build_sources
from .retrieve import RetrievalConfig, retrieve
from .store import KnowledgeBase
from .trace import Trace


class ToolError(Exception):
    """A mistake the model can fix. The message goes back to it."""


# Calculator ------------------------------------------------------------------------------

_OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}


def calculate(expression: str) -> float:
    """Arithmetic on numbers and nothing else. Never uses eval."""
    if len(expression) > 200:
        raise ToolError("The expression is too long.")
    if not re.search("[a-z]", expression):  # in max(3,700) the comma separates two numbers
        expression = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)

    def value(node: ast.AST) -> float:
        match node:
            case ast.Constant(value=int() | float() as number) if not isinstance(number, bool):
                return number
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
                a, b = value(left), value(right)
                if isinstance(op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                    raise ToolError("That power is too large.")
                return _OPERATORS[type(op)](a, b)
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _OPERATORS:
                return _OPERATORS[type(op)](value(operand))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](*map(value, args))
        raise ToolError(
            "Use only numbers, + - * / // % ** and round, min, max, abs, sqrt, ceil, floor."
        )

    try:
        result = value(ast.parse(expression.strip(), mode="eval").body)
        if isinstance(result, complex) or not math.isfinite(result):
            raise ToolError("The result is not a real number.")
        return round(result, 6)
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as error:
        raise ToolError(f"Can't work that out: {error}") from error
    except ZeroDivisionError as error:
        raise ToolError("That divides by zero.") from error


# Tables ----------------------------------------------------------------------------------


def _ends(values: list[str]) -> tuple[str, str]:
    return min(values, key=float), max(values, key=float)


class Tables:
    """CSV files as SQL tables that can be read and never changed."""

    MAX_ROWS = 50
    MAX_SECONDS = 2.0

    def __init__(self, folder: Path):
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self.schema: list[str] = []
        self.columns: dict[str, list[str]] = {}
        for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
            self._add(path)
        self._db.set_authorizer(self._authorise)

    def _add(self, path: Path) -> None:
        table = re.sub(r"\W", "_", path.stem)
        with path.open(encoding="utf-8-sig", newline="") as file:
            header, *rows = list(csv.reader(file))
        names = [re.sub(r"\W", "_", name) for name in header]
        self.columns[table] = names
        kinds = []
        for column in zip(*rows, strict=True):
            try:
                [float(v) for v in column]
                kinds.append("REAL" if any("." in v for v in column) else "INTEGER")
            except ValueError:
                kinds.append("TEXT")
        columns = ", ".join(f"{n} {k}" for n, k in zip(names, kinds, strict=True))
        self._db.execute(f"CREATE TABLE {table} ({columns})")
        self._db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(names))})", rows)
        self._db.commit()
        about = [
            f"{n} {self._values(sorted(set(column)), k)}"
            for n, k, column in zip(names, kinds, zip(*rows, strict=True), strict=True)
        ]
        example = ", ".join(f"{n}={v}" for n, v in zip(names, rows[0], strict=True))
        self.schema.append(f"{table}({columns}), {len(rows)} rows, for example {example}")
        del about

    @staticmethod
    def _values(values: list[str], kind: str) -> str:
        """What a column holds. A model that knows this doesn't have to guess a filter."""
        if kind == "TEXT" and len(values) <= 12:
            return "is " + ", ".join(repr(v) for v in values)
        low, high = (values[0], values[-1]) if kind == "TEXT" else _ends(values)
        return f"runs from {low} to {high}"

    @staticmethod
    def _authorise(action: int, a: str | None, b: str | None, *_: Any) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and b not in {
            "load_extension",
            "randomblob",
            "zeroblob",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def query(self, sql: str) -> str:
        deadline = time.monotonic() + self.MAX_SECONDS
        self._db.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cursor = self._db.execute(sql)
            rows = cursor.fetchmany(self.MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning) as error:
            raise ToolError(f"SQL error: {error}. {self._advice(str(error))}") from error
        finally:
            self._db.set_progress_handler(None, 0)
        if not cursor.description:
            raise ToolError("Write a SELECT statement.")
        lines = [" | ".join(d[0] for d in cursor.description)]
        lines += [
            " | ".join("" if v is None else str(v) for v in row) for row in rows[: self.MAX_ROWS]
        ]
        if not rows or all(v is None for v in rows[0]):
            lines[1:] = [f"(nothing matches. Tables: {' | '.join(self.schema)})"]
        elif len(rows) > 1:  # a small model miscounts long lists
            few = len(rows) <= self.MAX_ROWS
            lines.append(f"({len(rows)} rows)" if few else f"(only the first {self.MAX_ROWS} rows)")
        return "\n".join(lines)

    def _advice(self, error: str) -> str:
        """Where a column is, when a query looked for it in the wrong table."""
        tables = " | ".join(f"{t}({', '.join(names)})" for t, names in self.columns.items())
        if missing := re.search(r"no such column: (?:\w+\.)?(\w+)", error):
            name = missing[1]
            owner = next((t for t, names in self.columns.items() if name in names), "")
            advice = f"{name} is in {owner}." if owner else f"No table has {name}. Leave it out."
            return f"{advice} Tables: {tables}"
        return f"Tables: {tables}"


# Registry --------------------------------------------------------------------------------


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=300, description="What to look for, in plain words")


class CalculateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(description="Arithmetic such as (12 - 3) * 4.5")


class QueryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(max_length=2000, description="One SQLite SELECT statement")


@dataclass
class Evidence:
    """What the tools have shown the model so far in one run."""

    sources: list[Source] = field(default_factory=list)
    results: list[str] = field(default_factory=list)


class Toolbox:
    def __init__(
        self,
        base: KnowledgeBase,
        reranker: Reranker | None,
        tables: Tables,
        profile: Profile | None = None,
    ):
        self.base, self.reranker, self.tables = base, reranker, tables
        self.profile = profile or Profile()
        self._tools: dict[str, tuple[str, type[BaseModel], Callable[..., str]]] = {
            "search_documents": (
                f"Search {self.profile.name}. Returns numbered sources.",
                SearchArgs,
                self._search,
            ),
            "calculate": ("Do exact arithmetic.", CalculateArgs, self._calculate),
        }
        if tables.schema:
            self._tools["query_data"] = (
                "Run a read-only SQL query on the records. Tables: " + " | ".join(tables.schema),
                QueryArgs,
                self._query,
            )

    @property
    def definitions(self) -> list[dict[str, Any]]:
        documents = self.base.snapshot.documents.values()
        titles = [d.title for d in documents if not d.superseded]
        covers = f" It covers: {', '.join(titles)}." if len(titles) <= 30 else ""
        return [
            {
                "name": name,
                "description": about + (covers if name == "search_documents" else ""),
                "parameters": strict_schema(shape),
            }
            for name, (about, shape, _) in self._tools.items()
        ]

    def run(self, name: str, arguments: dict[str, Any], evidence: Evidence, trace: Trace) -> str:
        """Check the arguments and run a tool. Raises ToolError with a message for the model."""
        if name not in self._tools:
            raise ToolError(f"There is no tool {name!r}. Tools: {', '.join(self._tools)}")
        _, shape, function = self._tools[name]
        try:
            checked = shape.model_validate(arguments)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            )
            raise ToolError(f"Wrong arguments: {problems}") from error
        return function(evidence, trace, **checked.model_dump())

    def _search(self, evidence: Evidence, trace: Trace, query: str) -> str:
        base = self.base.snapshot
        config = RetrievalConfig(top_k=4)
        hits = retrieve(query, base, self.base.embedder, self.reranker, config, trace)
        if self.reranker:
            hits = [h for h in hits if h.score >= -8] or hits[:1]
        with trace.span("follow links") as span:
            links = follow(query, hits, base.entries, self.reranker, 2)
            span.set(links=[k.as_dict() for k in links])
        lines = []
        for source in build_sources(hits, base, True, 700, links):
            place = (source.doc_id, source.heading, source.text)
            known = next(
                (s for s in evidence.sources if (s.doc_id, s.heading, s.text) == place), None
            )
            if known is None:
                source.number = len(evidence.sources) + 1
                evidence.sources.append(source)
                known = source
            lines.append(f"[{known.number}] {known.heading}\n{known.text}")
        return "\n\n".join(lines) or "Nothing found."

    def _calculate(self, evidence: Evidence, trace: Trace, expression: str) -> str:
        result = f"{calculate(expression):.12g}"
        evidence.results.append(result)
        return result

    def _query(self, evidence: Evidence, trace: Trace, sql: str) -> str:
        result = self.tables.query(sql)
        evidence.results.append(result)
        return result
