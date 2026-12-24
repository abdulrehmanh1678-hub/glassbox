import asyncio

import pytest
from conftest import ScriptedLLM, call

from glassbox.agent import Agent
from glassbox.embed import OverlapReranker
from glassbox.tools import Evidence, Tables, Toolbox, ToolError, calculate
from glassbox.trace import Trace


@pytest.fixture
def toolbox(base, corpus):
    return Toolbox(base, OverlapReranker(), Tables(corpus / "data"))


def test_search_then_calculate_then_answer(toolbox):
    llm = ScriptedLLM(
        [
            call("search_documents", query="bulk tanks hold litres"),
            call("search_documents", query="fuel per day summer"),
        ],
        [call("calculate", expression="420000 // 1150")],
        "The tanks last 365 days [1].",
    )
    answer = Agent(llm, toolbox).ask("How long do the tanks last?")
    assert answer.status == "answered" and answer.check.ok
    roles = [m.role for m in llm.seen[2]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant", "tool"]
    assert llm.seen[2][-1].content == "365"


def test_a_number_no_tool_returned_is_flagged(toolbox):
    llm = ScriptedLLM([call("calculate", expression="2+2")], "It is 5 days.")
    assert Agent(llm, toolbox).ask("How long?").check.unsupported_numbers == ["5"]


def test_mistakes_go_back_to_the_model(toolbox):
    llm = ScriptedLLM(
        [call("fly", to="moon")],
        [call("calculate", expr="1")],
        [call("query_data", sql="SELECT nope FROM trips")],
        [call("calculate", expression="1/0")],
        "I couldn't find that.",
    )
    answer = Agent(llm, toolbox).ask("?")
    replies = [m for m in llm.seen[-1] if m.role == "tool"]
    assert all(m.is_error for m in replies)
    for text, reply in zip(
        ("no tool", "Wrong arguments", "no such column", "zero"), replies, strict=True
    ):
        assert text in reply.content
    assert answer.status == "unknown"


def test_a_loop_is_cut_short(toolbox):
    llm = ScriptedLLM(*[[call("calculate", expression="1+1")]] * 3, "It is 2.")
    answer = Agent(llm, toolbox, max_steps=4).ask("?")
    assert "already made this call" in llm.seen[-1][-2].content
    assert llm.options[-1]["tools"] == [] and answer.text == "It is 2."


def test_the_token_budget_forces_an_answer(toolbox):
    llm = ScriptedLLM([call("calculate", expression="1+1")], "It is 2.")
    Agent(llm, toolbox, max_tokens=5).ask("?")
    assert llm.options[-1]["tools"] == []


def test_source_numbers_stay_the_same_across_searches(toolbox):
    evidence, trace = Evidence(), Trace("t", "t")
    first = toolbox.run("search_documents", {"query": "bulk tanks litres"}, evidence, trace)
    count = len(evidence.sources)
    assert toolbox.run("search_documents", {"query": "bulk tanks litres"}, evidence, trace) == first
    assert len(evidence.sources) == count


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("(420000 - 60000) / 1150", 313.043478),
        ("round(300/22, 1)", 13.6),
        ("-2**2", -4),
        ("max(3, 7)", 7),
    ],
)
def test_calculator(expression, value):
    assert calculate(expression) == value


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "a + 1",
        "9**9**9",
        "'a' * 3",
        "(1).real",
        "1/0",
        "[1]",
        "True + 1",
        "(-1) ** 0.5",
        "1e308 * 10",
        "+" * 300,
        "(" * 150,
        "round(1, key=2)",
        "",
    ],
)
def test_calculator_refuses_everything_else(expression):
    with pytest.raises(ToolError):
        calculate(expression)


def test_sql_answers_questions(corpus):
    tables = Tables(corpus / "data")
    assert (
        tables.query("SELECT count(*) AS n FROM trips WHERE destination = 'Lindqvist Hut'")
        == "n\n3"
    )
    assert "(no rows)" in tables.query("SELECT * FROM trips WHERE people > 99")
    assert "only the first 50 rows" in tables.query("SELECT * FROM daily_log")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM trips",
        "DROP TABLE trips",
        "INSERT INTO trips VALUES (1,2,3,4,5,6,7)",
        "UPDATE trips SET nights = 0",
        "ATTACH 'x.db' AS x",
        "PRAGMA table_info(trips)",
        "CREATE TABLE x (a)",
        "SELECT 1; DROP TABLE trips",
        "SELECT load_extension('x')",
        "",
        "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c) SELECT count(*) FROM c",
    ],
)
def test_sql_can_only_read_and_only_briefly(corpus, sql):
    tables = Tables(corpus / "data")
    tables.MAX_SECONDS = 0.2
    with pytest.raises(ToolError):
        tables.query(sql)
    assert tables.query("SELECT count(*) AS n FROM trips") == "n\n10"


def test_mcp_clients_get_the_same_tools(toolbox):
    pytest.importorskip("mcp")
    from mcp import Client

    from glassbox.mcp_server import build

    async def talk():
        async with Client(build(toolbox)) as client:
            tools = (await client.list_tools()).tools
            result = await client.call_tool("calculate", {"expression": "6*7"})
            bad = await client.call_tool("query_data", {"sql": "DROP TABLE trips"})
            return tools, result, bad

    tools, result, bad = asyncio.run(talk())
    assert {t.name for t in tools} == {"search_documents", "calculate", "query_data"}
    assert result.content[0].text == "42"
    assert bad.is_error
