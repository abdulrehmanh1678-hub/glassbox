from pypdf import PdfWriter

from glassbox.embed import HashEmbedder, unit
from glassbox.ingest import (
    chunk_document,
    load_file,
    semantic_splitter,
    split_fixed,
    split_structured,
    tables_as_rows,
)
from glassbox.store import KnowledgeBase


def test_markdown_becomes_sections_with_their_headings(corpus):
    document = load_file(corpus / "vehicles.md")
    assert document.title == "Vehicles"
    assert document.sections[0].path == ("Vehicles", "The fleet")
    assert "Booking" in [s.path[-1] for s in document.sections]


def test_headings_in_code_and_comments_are_not_headings(tmp_path):
    file = tmp_path / "a.md"
    file.write_text("# A\n<!-- # hidden -->\n```\n# not a heading\n```\ntext\n", encoding="utf-8")
    (section,) = load_file(file).sections
    assert section.path == ("A",)
    assert "hidden" not in section.text and "# not a heading" in section.text


def test_html_drops_menus_and_scripts(corpus):
    document = load_file(corpus / "galley-and-stores.html")
    text = " ".join(s.text for s in document.sections)
    assert document.title == "Galley and stores"
    assert document.sections[0].path == ("Galley and stores", "Meals")
    assert "gluten-free loaf" in text
    assert "not content" not in text and "Print" not in text


def test_an_empty_pdf_gives_no_sections(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(tmp_path / "blank.pdf")
    assert load_file(tmp_path / "blank.pdf").sections == ()


def test_table_rows_keep_their_column_names(corpus):
    chunks = chunk_document(load_file(corpus / "vehicles.md"))
    petrel = next(c for c in chunks if "Petrel" in c.text)
    assert "Vehicle: Petrel; Type: Tracked carrier; Seats: 5" in petrel.text
    assert petrel.indexed_text.startswith("Vehicles > The fleet")


def test_tables_are_spelled_out_for_the_model():
    text = "Before.\n\n| Role | Name |\n|---|---|\n| Doctor | Farah |\n\nAfter."
    assert tables_as_rows(text) == "Before.\n\nRole: Doctor; Name: Farah\n\nAfter."


def test_no_splitter_loses_words():
    text = "\n\n".join(f"Sentence number {i} is here. Another one follows it." for i in range(40))
    embed = HashEmbedder().documents
    for split in (split_fixed, split_structured, semantic_splitter(embed)):
        chunks = split(text)
        assert len(chunks) > 1
        assert set(" ".join(chunks).split()) == set(text.split())


def test_fixed_windows_overlap():
    first, second = split_fixed(" ".join(map(str, range(150))), 90, 15)[:2]
    assert first.split()[-15:] == second.split()[:15]


def test_semantic_splitter_cuts_where_the_topic_changes():
    text = "The dog barks. The dog runs. The dog sleeps. Fuel is cold. Fuel is heavy. Fuel is blue."
    chunks = semantic_splitter(HashEmbedder(4096).documents, 20)(text)
    assert chunks[0].count("dog") == 3 and "Fuel" not in chunks[0]


def test_ingesting_again_only_does_what_changed(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\nThe pump is red.", encoding="utf-8")
    (docs / "b.md").write_text("# B\nThe door is blue.", encoding="utf-8")
    base = KnowledgeBase(tmp_path / "kb.db", HashEmbedder())
    first = base.ingest(docs)
    assert (first.added, first.embedded) == (["a.md", "b.md"], 2)
    assert base.ingest(docs).unchanged == 2

    before = base.snapshot.version
    (docs / "a.md").write_text("# A\nThe pump is green.", encoding="utf-8")
    (docs / "b.md").unlink()
    (docs / "c.md").write_text("# B\nThe door is blue.", encoding="utf-8")
    (docs / "bad.pdf").write_bytes(b"not a pdf")
    second = base.ingest(docs)
    assert (second.added, second.updated, second.removed) == (["c.md"], ["a.md"], ["b.md"])
    assert second.embedded == 1  # c.md has the same text as b.md had
    assert "bad.pdf" in second.failed
    assert base.snapshot.version != before
    base.close()

    reopened = KnowledgeBase(tmp_path / "kb.db", HashEmbedder())
    assert [c.text for c in reopened.snapshot.chunks] == ["The pump is green.", "The door is blue."]
    reopened.close()


def test_unit_vectors_survive_zeros():
    import numpy as np

    assert unit(np.zeros((1, 3))).tolist() == [[0, 0, 0]]
