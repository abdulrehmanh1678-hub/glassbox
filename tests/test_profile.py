import zipfile

import pytest
from conftest import ScriptedLLM, says

from glassbox.agent import Agent
from glassbox.app import Glassbox, Settings
from glassbox.embed import HashEmbedder, OverlapReranker
from glassbox.ingest import load_file
from glassbox.profile import Profile

TOML = """
title = "Ask the choir"
name = "the notes of a choir"
[[starters]]
question = "When do we sing?"
"""


def test_a_folder_says_what_it_is_about(tmp_path):
    (tmp_path / "glassbox.toml").write_text(TOML, encoding="utf-8")
    profile = Profile.load(tmp_path)
    assert profile.name == "the notes of a choir" and profile.starters[0].mode == "rag"
    assert Profile.load(tmp_path / "elsewhere") == Profile()


@pytest.mark.parametrize("text", ["title = ", 'colour = "red"', '[[starters]]\nwhy = "x"'])
def test_a_mistake_in_the_file_names_the_file(tmp_path, text):
    (tmp_path / "glassbox.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"glassbox\.toml"):
        Profile.load(tmp_path)


def test_other_documents_need_no_change_in_the_code(tmp_path):
    folder = tmp_path / "choir"
    (folder / "2025").mkdir(parents=True)
    (folder / "glassbox.toml").write_text(TOML, encoding="utf-8")
    (folder / "2025" / "plan.md").write_text(
        "# Plan\nRehearsals start at 19:30 on Mondays.", encoding="utf-8"
    )
    llm = ScriptedLLM(says("At 19:30.", "Rehearsals start at 19:30"))
    settings = Settings(corpus=folder, state=tmp_path / "state")
    box = Glassbox(settings, llm, HashEmbedder(), OverlapReranker())
    box.ingest()
    answer = box.rag.ask("When do rehearsals start?")
    assert answer.check.ok and answer.sources[0].doc_id == "2025/plan.md"
    assert "excerpts of the notes of a choir" in llm.seen[0][0].content
    tools = Agent(llm, box.toolbox)._describe_tools()
    assert "It covers: Plan." in tools and "query_data" not in tools
    assert "station" not in str(llm.seen).lower() + tools.lower()
    box.close()


def test_word_files_keep_their_headings_and_tables(tmp_path):
    space = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

    def paragraph(text, style=""):
        look = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        return f"<w:p>{look}<w:r><w:t>{text}</w:t></w:r></w:p>"

    rows = [("Name", "Part"), ("Ann", "Alto"), ("Ben", "Bass")]
    table = "".join(
        f"<w:tr>{''.join(f'<w:tc>{paragraph(c)}</w:tc>' for c in r)}</w:tr>" for r in rows
    )
    body = (
        paragraph("Choir", "Title")
        + paragraph("People", "Heading2")
        + paragraph("We are two.")
        + f"<w:tbl>{table}</w:tbl>"
    )
    path = tmp_path / "choir.docx"
    with zipfile.ZipFile(path, "w") as file:
        file.writestr(
            "word/document.xml", f"<w:document {space}><w:body>{body}</w:body></w:document>"
        )
    document = load_file(path)
    (section,) = document.sections
    assert document.title == "Choir" and section.path == ("Choir", "People")
    assert section.text.startswith("We are two.") and "| Ann | Alto |" in section.text
