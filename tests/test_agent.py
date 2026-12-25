import asyncio
import json

import pytest
from conftest import ScriptedLLM, call

from glassbox.agent import Agent, invented_numbers, needless_numbers
from glassbox.embed import OverlapReranker
from glassbox.tools import Evidence, Tables, Toolbox, ToolError, calculate
from glassbox.trace import Trace


@pytest.fixture
def toolbox(base, corpus):
    return Toolbox(base, OverlapReranker(), Tables(corpus / "data"))


def native(llm, toolbox, **options):
    return Agent(llm, toolbox, native_tools=True, **options)


def step(action, text, facts="", missing="nothing"):
    return json.dumps({"1_facts": facts, "2_missing": missing, "3_action": action, "4_input": text})


def test_small_models_work_in_structured_steps(toolbox):
    llm = ScriptedLLM(
        step("search_documents", "bulk tanks hold litres"),
        step("calculate", "420,000 // 1,150"),
        step("answer", "The tanks last 365 days [1]."),
    )
    answer = Agent(llm, toolbox).ask("How long do the tanks last?")
    assert answer.status == "answered" and answer.check.ok
    choices = [o["schema"]["properties"]["3_action"]["enum"] for o in llm.options]
    assert "answer" not in choices[0] and "answer" in choices[1]
    assert "Result of calculate:\n365" in llm.seen[2][-1].content
    assert "daily_log" in llm.seen[0][0].content


def test_an_answer_with_something_missing_is_sent_back_once(toolbox):
    llm = ScriptedLLM(
        step("search_documents", "doctor"),
        step("answer", "The doctor.", missing="the name of the doctor"),
        step("search_documents", "who is the doctor"),
        step("answer", "Nothing."),
        step("answer", "Farah Nasser [1].", missing="the name of the doctor"),
    )
    answer = Agent(llm, toolbox).ask("Who is the doctor, by name?")
    assert answer.text == "Farah Nasser [1]."
    assert "still missing: the name of the doctor" in llm.seen[2][-1].content
    assert "answer" not in llm.options[2]["schema"]["properties"]["3_action"]["enum"]
    assert "was empty" in llm.seen[4][-1].content


def test_a_rounded_result_needs_no_citation(toolbox):
    llm = ScriptedLLM(step("calculate", "100 / 7"), step("answer", "It is 14.3."))
    check = Agent(llm, toolbox).ask("What is 100 / 7?").check
    assert check.ok and check.from_tools == ["14.3"] and check.unsupported_numbers == []


def test_an_answer_left_in_the_notes_is_used(toolbox):
    for lost in ("none", "Who is the doctor?"):
        reply = step("answer", lost, facts="The doctor is Farah Nasser.")
        llm = ScriptedLLM(step("search_documents", "doctor"), reply, reply)
        answer = Agent(llm, toolbox).ask("Who is the doctor?")
        assert answer.text == "The doctor is Farah Nasser."


def test_a_needless_conversion_is_questioned_once(toolbox):
    odd = step("calculate", "410 / 28 * 60")
    llm = ScriptedLLM(odd, odd, step("answer", "878.6 hours."))
    Agent(llm, toolbox).ask("How many hours does it take at 28 km/h for 410 km?")
    assert "Nothing so far mentions 60" in llm.seen[1][-1].content
    assert "Result of calculate:\n878.571429" in llm.seen[2][-1].content


@pytest.mark.parametrize(
    "expression, question, needless",
    [
        ("45 * 17 / 24", "How many litres in a week?", ["24"]),
        ("45 * 17 * 7", "How many litres in a week?", []),
        ("90 / 60", "How many hours are 90 minutes?", []),
        ("(45 + 17 + 17) / 3", "What is the average?", []),
        ("75793 / 3", "What is the total?", ["3"]),
    ],
)
def test_conversions_need_a_reason(expression, question, needless):
    assert needless_numbers(expression, question, "45 litres, 17 people") == needless


def test_calculating_with_invented_numbers_is_refused(toolbox):
    llm = ScriptedLLM(
        step("calculate", "200 * 7"), step("calculate", "7 * 24"), step("answer", "168 hours.")
    )
    Agent(llm, toolbox).ask("How many hours are in a week?")
    assert "No result so far contains 200" in llm.seen[1][-1].content
    assert "answer" not in llm.options[1]["schema"]["properties"]["3_action"]["enum"]


@pytest.mark.parametrize(
    "expression, invented",
    [
        ("3200 * 7", []),
        ("3,200 * 0.4", []),
        ("3200 * 1.4 / 60", []),
        ("14.64 + 1", []),
        ("3300 * 7", ["3300"]),
        ("20 * 120", ["120", "20"]),
    ],
)
def test_numbers_need_a_source(expression, invented):
    known = "It makes 3,200 litres a day, with 40 percent spare. 14.642857"
    assert invented_numbers(expression, known) == invented


def test_structured_steps_end_on_time(toolbox):
    llm = ScriptedLLM(
        step("calculate", "1+1"), step("calculate", "1+1"), step("answer", "It is 2.")
    )
    assert Agent(llm, toolbox, max_steps=3).ask("?").text == "It is 2."
    assert "already made this call" in llm.seen[2][-2].content
    assert llm.options[-1]["schema"]["properties"]["3_action"]["enum"] == ["answer"]


def test_search_then_calculate_then_answer(toolbox):
    llm = ScriptedLLM(
        [
            call("search_documents", query="bulk tanks hold litres"),
            call("search_documents", query="fuel per day summer"),
        ],
        [call("calculate", expression="420000 // 1150")],
        "The tanks last 365 days [1].",
    )
    answer = native(llm, toolbox).ask("How long do the tanks last?")
    assert answer.status == "answered" and answer.check.ok
    roles = [m.role for m in llm.seen[2]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant", "tool"]
    assert llm.seen[2][-1].content == "365"


def test_a_number_no_tool_returned_is_flagged(toolbox):
    llm = ScriptedLLM([call("calculate", expression="2+2")], "It is 5 days.")
    assert native(llm, toolbox).ask("How long?").check.unsupported_numbers == ["5"]


def test_mistakes_go_back_to_the_model(toolbox):
    llm = ScriptedLLM(
        [call("fly", to="moon")],
        [call("calculate", expr="1")],
        [call("query_data", sql="SELECT nope FROM trips")],
        [call("calculate", expression="1/0")],
        "I couldn't find that.",
    )
    answer = native(llm, toolbox).ask("?")
    replies = [m for m in llm.seen[-1] if m.role == "tool"]
    assert all(m.is_error for m in replies)
    for text, reply in zip(
        ("no tool", "Wrong arguments", "no such column", "zero"), replies, strict=True
    ):
        assert text in reply.content
    assert answer.status == "unknown"


def test_a_loop_is_cut_short(toolbox):
    llm = ScriptedLLM(*[[call("calculate", expression="1+1")]] * 3, "It is 2.")
    answer = native(llm, toolbox, max_steps=4).ask("?")
    assert "already made this call" in llm.seen[-1][-2].content
    assert llm.options[-1]["tools"] == [] and answer.text == "It is 2."


def test_the_token_budget_forces_an_answer(toolbox):
    llm = ScriptedLLM([call("calculate", expression="1+1")], "It is 2.")
    native(llm, toolbox, max_tokens=5).ask("?")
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
        ("max(3,700)", 700),
        ("1,150 * 2", 2300),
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
    assert "nothing matches" in tables.query("SELECT * FROM trips WHERE people > 99")
    assert "only the first 50 rows" in tables.query("SELECT * FROM daily_log")
    assert tables.query("SELECT vehicle FROM trips WHERE nights > 0").endswith(" rows)")
    with pytest.raises(ToolError, match=r"wind_knots is in daily_log\."):
        tables.query("SELECT max(wind_knots) FROM trips")
    with pytest.raises(ToolError, match=r"No table has station\. Leave it out\."):
        tables.query("SELECT * FROM trips WHERE station = 1")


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
