import pytest

from glassbox.embed import OverlapReranker
from glassbox.links import Entries, follow
from glassbox.types import Chunk, Hit


def chunk(text, *path, doc="a.md"):
    return Chunk(text[:16], doc, 0, path or ("Title",), text)


PEOPLE = chunk(
    "Role: Head mechanic; Name: Bram Okafor; Call sign: Anvil\n"
    "Role: Cook; Name: Milo Hartley; Call sign: Pepper",
    "People",
    "Crew",
)
PROSE = chunk(
    "Jonas Pike is the laboratory manager. He sweeps, and is the waste coordinator.", "People"
)
BUILDINGS = chunk("Building: The Barn; Use: Workshop; Built: 2009", "Station", "Buildings")
HUT = chunk("It has food for 20 people.", "Emergencies", "Emergency refuge")


@pytest.fixture
def entries():
    return Entries([PEOPLE, PROSE, BUILDINGS, HUT])


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("The fire team is led by the head mechanic.", ["Head mechanic"]),
        ("Ask the Head Mechanic's deputy.", ["Head mechanic"]),
        ("The waste coordinator signs it.", ["waste coordinator"]),
        ("Everyone moves to the emergency refuge.", ["Emergency refuge"]),
        ("Call Bram Okafor or Jonas Pike.", ["Bram Okafor", "Jonas Pike"]),
        ("The Barn is warm.", ["Barn"]),
        ("They raise a barn and cook a lot.", []),  # one word needs its capital
        ("He is late.", []),
    ],
)
def test_names_are_found_where_they_are_used(entries, text, names):
    assert [e.name for e in entries.used_in(text)] == names


def test_an_explanation_that_leans_on_the_sentence_before_brings_it_along(entries):
    (entry,) = entries.used_in("Tell the waste coordinator.")
    assert entry.text.startswith("Jonas Pike") and entry.text.endswith("waste coordinator.")


def test_only_links_that_help_with_the_question_are_followed(entries):
    fire = chunk("The fire team is led by the head mechanic. They muster at the Barn.", "Fire")
    links = follow(
        "Which call sign does the leader of the fire team have?",
        [Hit(fire, 1.0)],
        entries,
        OverlapReranker(),
        2,
    )
    assert [k.entry.name for k in links] == ["Head mechanic"]
    assert "Anvil" in links[0].entry.text and links[0].sentence.startswith("The fire team")


def test_a_passage_does_not_link_to_itself(entries):
    assert follow("Who is the cook?", [Hit(PEOPLE, 1.0)], entries, None, 2) == []


def test_without_a_reranker_the_first_links_win(entries):
    passage = chunk("The cook and the head mechanic... The Cook decides.", "Rota")
    names = [k.entry.name for k in follow("?", [Hit(passage, 1.0)], entries, None, 1)]
    assert names == ["Head mechanic"]


def test_old_policies_and_held_back_text_explain_nothing(base):
    entries = base.snapshot.entries
    assert len(entries) > 50
    assert not any("2023" in e.chunk.doc_id for _, e in entries._found.values())
