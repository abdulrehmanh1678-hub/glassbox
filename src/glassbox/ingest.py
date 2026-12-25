"""Ingestion: files to documents, documents to chunks."""

from __future__ import annotations

import hashlib
import re
import zipfile
from collections.abc import Callable, Sequence
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .guard import screen
from .text import estimate_tokens, sentences
from .types import Chunk, Document, Section

SUPPORTED = {".md", ".txt", ".html", ".htm", ".pdf", ".docx"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")


# Loading ---------------------------------------------------------------------------------


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        return {}, text
    pairs = (line.split(":", 1) for line in match[1].splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in pairs}, text[match.end() :]


def _markdown_sections(text: str, title: str) -> list[Section]:
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    fenced = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            names = tuple(name for _, name in path)
            if not names or names[0] != title:
                names = (title, *names)
            sections.append(Section(names, content))
        body.clear()

    for line in re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).splitlines():
        fenced ^= line.lstrip().startswith("```")
        heading = None if fenced else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading[1])
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading[2]))
        else:
            body.append(line)
    flush()
    return sections


class _HtmlToMarkdown(HTMLParser):
    """Keeps headings, paragraphs and list items. Drops scripts, styles and menus."""

    SKIP = frozenset({"script", "style", "nav", "footer", "template", "noscript"})
    BLOCK = frozenset({"p", "li", "div", "tr", "section", "br", "h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.meta: dict[str, str] = {}
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "meta" and values.get("name"):
            self.meta[str(values["name"])] = values.get("content") or ""
        elif tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.out.append("\n\n" + ("#" * int(tag[1]) + " " if tag[0] == "h" else ""))

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.out.append(re.sub(r"\s+", " ", data))


def _docx_to_markdown(path: Path) -> str:
    """Headings, paragraphs and tables of a Word file. It is a zip with the text in one XML."""
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def text(node: ElementTree.Element) -> str:
        return "".join(t.text or "" for t in node.iter(f"{word}t")).strip()

    def style(paragraph: ElementTree.Element) -> str:
        found = paragraph.find(f"{word}pPr/{word}pStyle")
        return found.get(f"{word}val", "") if found is not None else ""

    with zipfile.ZipFile(path) as file:
        body = ElementTree.fromstring(file.read("word/document.xml"))[0]
    out = []
    for node in body:
        if node.tag == f"{word}p" and text(node):
            level = re.fullmatch(r"Heading([1-6])|(Title)", style(node))
            out.append(("#" * int(level[1] or 1) + " " if level else "") + text(node))
        elif node.tag == f"{word}tbl":
            rows = [
                "| " + " | ".join(text(c).replace("|", "/") for c in row.iter(f"{word}tc")) + " |"
                for row in node.iter(f"{word}tr")
            ]
            out.append("\n".join([rows[0], "|" + "---|" * (rows[0].count("|") - 1), *rows[1:]]))
    return "\n\n".join(out)


def load_file(path: Path, name: str = "") -> Document:
    """Read one file into sections. The file name is the document's id."""
    name = name or path.name
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type: {path.name}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        title = path.stem
        sections = [
            Section((title, f"Page {i}"), text.strip())
            for i, text in enumerate(pages, 1)
            if text.strip()
        ]
        return Document(name, title, tuple(sections))

    if suffix == ".docx":
        text = _docx_to_markdown(path)
    else:
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    meta: dict[str, str] = {}
    if suffix in {".html", ".htm"}:
        parser = _HtmlToMarkdown()
        parser.feed(text)
        meta, text = parser.meta, "".join(parser.out)
        meta.setdefault("title", parser.title.strip())
    else:
        meta, text = _front_matter(text)
    first = re.search(r"^# +(.+?)\s*#*$", text, re.MULTILINE)
    title = meta.get("title") or (first[1] if first else path.stem.replace("-", " ").capitalize())
    return Document(name, title, tuple(_markdown_sections(text, title)), meta)


# Chunking --------------------------------------------------------------------------------

Splitter = Callable[[str], list[str]]


def split_fixed(text: str, size: int = 90, overlap: int = 15) -> list[str]:
    """Windows of `size` words. The baseline: blind to sentences and tables."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def _table_rows(block: str) -> list[str] | None:
    """Rewrite a Markdown table as one "column: value" line per row."""
    lines = [line.strip() for line in block.splitlines()]
    if len(lines) < 3 or not all(line.startswith("|") for line in lines):
        return None
    if not re.fullmatch(r"[|\s:-]+", lines[1]):
        return None
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
    header = cells[0]
    return ["; ".join(f"{h}: {c}" for h, c in zip(header, row, strict=False)) for row in cells[2:]]


def tables_as_rows(text: str) -> str:
    """The same text with its tables spelled out. Small models misread columns of bars."""
    blocks = re.split(r"\n\s*\n", text)
    return "\n\n".join("\n".join(_table_rows(b.strip()) or [b.strip()]) for b in blocks)


def split_structured(text: str, max_tokens: int = 120) -> list[str]:
    """Pack whole paragraphs, sentences and table rows into chunks.

    Each table row keeps its column names, so it makes sense away from the table.
    """
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        rows = _table_rows(block)
        if rows:
            units.extend(rows)
        elif estimate_tokens(block) <= max_tokens:
            units.append(block)
        else:
            units.extend(sentences(block))

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and estimate_tokens("\n".join([*current, unit])) > max_tokens:
            chunks.append("\n".join(current))
            current = []
        current.append(unit)
    if current:
        chunks.append("\n".join(current))
    return chunks


def semantic_splitter(
    embed: Callable[[Sequence[str]], np.ndarray], percentile: float = 25
) -> Splitter:
    """Start a new chunk where neighbouring sentences are least alike."""

    def split(text: str) -> list[str]:
        units = [
            unit
            for block in re.split(r"\n\s*\n", text)
            if block.strip()
            for unit in (_table_rows(block.strip()) or sentences(block))
        ]
        if len(units) < 4:
            return ["\n".join(units)] if units else []
        vectors = embed(units)
        similarity = np.sum(vectors[:-1] * vectors[1:], axis=1)
        limit = np.percentile(similarity, percentile)
        chunks = [[units[0]]]
        for unit, score in zip(units[1:], similarity, strict=True):
            if score <= limit:
                chunks.append([unit])
            else:
                chunks[-1].append(unit)
        return ["\n".join(chunk) for chunk in chunks]

    return split


def chunk_document(document: Document, split: Splitter = split_structured) -> list[Chunk]:
    chunks = []
    for index, section in enumerate(document.sections):
        for text in split(section.text):
            key = f"{document.id}|{index}|{text}"
            finding = screen(text)
            chunks.append(
                Chunk(
                    id=hashlib.sha256(key.encode()).hexdigest()[:16],
                    doc_id=document.id,
                    section=index,
                    path=section.path,
                    text=text,
                    superseded=document.superseded,
                    quarantined=finding,
                )
            )
    return chunks
