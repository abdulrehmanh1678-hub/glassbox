"""The knowledge base on disk, and the ingestion run that fills it."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .embed import Embedder
from .index import BM25, FlatIndex
from .ingest import SUPPORTED, Splitter, chunk_document, load_file, split_structured
from .links import Entries
from .types import Chunk, Document, Section

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, hash TEXT, title TEXT, meta TEXT, sections TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, doc_id TEXT, position INTEGER, section INTEGER,
    path TEXT, text TEXT, superseded INTEGER, quarantined TEXT);
CREATE TABLE IF NOT EXISTS vectors (
    model TEXT, hash TEXT, vector BLOB, PRIMARY KEY (model, hash));
"""


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    embedded: int = 0
    failed: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Snapshot:
    """An immutable view for searching. Ingestion replaces it in one step."""

    chunks: list[Chunk]
    vectors: np.ndarray
    bm25: BM25
    dense: FlatIndex
    entries: Entries
    documents: dict[str, Document]
    version: str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class KnowledgeBase:
    def __init__(self, path: Path | str, embedder: Embedder, split: Splitter = split_structured):
        self.embedder = embedder
        self._split = split
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self.snapshot = self._load()

    def ingest(self, folder: Path) -> IngestReport:
        """Make the knowledge base match a folder. Only new text is embedded."""
        report = IngestReport()
        with self._lock:
            known = dict(self._db.execute("SELECT id, hash FROM documents"))
            files = {
                name: path
                for path in sorted(folder.rglob("*"))
                if path.suffix.lower() in SUPPORTED
                and not (name := path.relative_to(folder).as_posix()).startswith(".")
            }
            for name, path in files.items():
                # The splitter and the screen are code: a change in them must rebuild too.
                digest = hashlib.sha256(path.read_bytes()).hexdigest() + self._recipe
                if known.get(name) == digest:
                    report.unchanged += 1
                    continue
                try:
                    document = load_file(path, name)
                    chunks = chunk_document(document, self._split)
                except Exception as error:  # one bad file must not stop the rest
                    report.failed[name] = f"{type(error).__name__}: {error}"
                    continue
                report.embedded += self._embed([c.indexed_text for c in chunks])
                self._write(document, chunks, digest)
                (report.updated if name in known else report.added).append(name)
            for name in known.keys() - files.keys():
                with self._db:
                    self._db.execute("DELETE FROM documents WHERE id = ?", (name,))
                    self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (name,))
                report.removed.append(name)
            if report.added or report.updated or report.removed:
                self.snapshot = self._load()
        return report

    @property
    def _recipe(self) -> str:
        return ":v1:" + getattr(self._split, "__name__", "custom")

    def _embed(self, texts: Sequence[str]) -> int:
        model = self.embedder.name
        missing = {
            _digest(t): t
            for t in texts
            if not self._db.execute(
                "SELECT 1 FROM vectors WHERE model = ? AND hash = ?", (model, _digest(t))
            ).fetchone()
        }
        if missing:
            vectors = self.embedder.documents(list(missing.values()))
            with self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                    [(model, h, v.tobytes()) for h, v in zip(missing, vectors, strict=True)],
                )
        return len(missing)

    def _write(self, document: Document, chunks: list[Chunk], digest: str) -> None:
        sections = json.dumps([[s.path, s.text] for s in document.sections])
        with self._db:
            self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (document.id,))
            self._db.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?)",
                (document.id, digest, document.title, json.dumps(document.meta), sections),
            )
            self._db.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.id,
                        c.doc_id,
                        i,
                        c.section,
                        json.dumps(c.path),
                        c.text,
                        int(c.superseded),
                        c.quarantined,
                    )
                    for i, c in enumerate(chunks)
                ],
            )

    def _load(self) -> Snapshot:
        documents = {
            row[0]: Document(
                row[0],
                row[1],
                tuple(Section(tuple(path), text) for path, text in json.loads(row[3])),
                json.loads(row[2]),
            )
            for row in self._db.execute(
                "SELECT id, title, meta, sections FROM documents ORDER BY id"
            )
        }
        chunks = [
            Chunk(r[0], r[1], r[2], tuple(json.loads(r[3])), r[4], bool(r[5]), r[6])
            for r in self._db.execute(
                "SELECT id, doc_id, section, path, text, superseded, quarantined "
                "FROM chunks ORDER BY doc_id, position"
            )
        ]
        texts = [c.indexed_text for c in chunks]
        self._embed(texts)
        vectors = np.zeros((len(chunks), self.embedder.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            (blob,) = self._db.execute(
                "SELECT vector FROM vectors WHERE model = ? AND hash = ?",
                (self.embedder.name, _digest(text)),
            ).fetchone()
            vectors[i] = np.frombuffer(blob, dtype=np.float32)
        version = _digest("".join(c.id for c in chunks) + self.embedder.name)[:12]
        # Links lead only to text that may be shown: nothing held back, nothing out of date.
        entries = Entries(c for c in chunks if not c.quarantined and not c.superseded)
        return Snapshot(
            chunks, vectors, BM25(texts), FlatIndex(vectors), entries, documents, version
        )

    def close(self) -> None:
        self._db.close()
