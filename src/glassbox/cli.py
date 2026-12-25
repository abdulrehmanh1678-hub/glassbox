"""Command line: ask, serve, evaluate, benchmark, and speak MCP."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .app import Glassbox, Settings, create_app, make_llm
from .evals import Question, Report, eval_answers, eval_retrieval, load_questions
from .index import HNSW, FlatIndex
from .llm import LLM, Cassette
from .rag import Answer, RagConfig, RagPipeline
from .retrieve import RetrievalConfig

RECORDINGS, RESULTS = Path("eval/recordings"), Path("eval/results")
SPLITS = ["practice", "test", "practice-agent", "test-agent"]


def settings_from(args: argparse.Namespace) -> Settings:
    env = os.environ.get
    return Settings(
        corpus=args.corpus,
        state=args.state,
        models=Path(env("GLASSBOX_MODELS", "models/tiny")),
        provider=args.provider,
        model=args.model,
        ollama_url=env("OLLAMA_URL", "http://127.0.0.1:11434"),
    )


def open_box(args: argparse.Namespace, llm: LLM | None = None) -> Glassbox:
    box = Glassbox(settings_from(args), llm)
    report = box.ingest()
    if report.added or report.updated or report.removed or report.failed:
        print(
            f"Documents: {len(report.added)} added, {len(report.updated)} updated, "
            f"{len(report.removed)} removed. {report.embedded} new chunks embedded.",
            file=sys.stderr,
        )
    for name, why in report.failed.items():
        print(f"Could not read {name}: {why}", file=sys.stderr)
    return box


def cmd_ask(args: argparse.Namespace) -> int:
    box = open_box(args)
    events = box.agent.run(args.question) if args.agent else box.rag.run(args.question)
    for event in events:
        if event.kind == "span" and args.trace:
            span = event.data
            print(
                f"  {'  ' * span['depth']}{span['name']:<20} {span['ms']:>8.0f} ms", file=sys.stderr
            )
        elif event.kind == "answer":
            answer: Answer = event.data
            print(answer.text)
            for source in answer.sources:
                if source.number in answer.check.cited:
                    print(f"  [{source.number}] {source.heading} ({source.doc_id})")
            return 1 if answer.status == "error" else 0
    return 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    box = open_box(args)
    print(f"glassbox with {box.llm.name}: http://{args.host}:{args.port}")
    uvicorn.run(create_app(box), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import build

    build(open_box(args).toolbox).run("stdio")
    return 0


# How to search, and how many names to follow.
ABLATIONS: dict[str, tuple[RetrievalConfig, int]] = {
    "Keywords only": (RetrievalConfig(vectors=False, rerank=False), 0),
    "Vectors only": (RetrievalConfig(keywords=False, rerank=False), 0),
    "Both, fused": (RetrievalConfig(rerank=False), 0),
    "Both, fused, reranked": (RetrievalConfig(), 0),
    "The same, old policies included": (RetrievalConfig(skip_superseded=False), 0),
    "Reranked, following names": (RetrievalConfig(), RagConfig.links),
}


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    box = open_box(args)
    questions = load_questions(args.questions, args.split)
    print("| Search | Recall@k | MRR | nDCG | Fact in the text |\n|---|---|---|---|---|")
    for name, (config, links) in ABLATIONS.items():
        r = eval_retrieval(
            questions, box.base.snapshot, box.base.embedder, box.rag.reranker, config, links
        )
        print(
            f"| {name} | {r['recall']:.2f} | {r['mrr']:.2f} | {r['ndcg']:.2f} | {r['fact']:.0%} |"
        )
    if args.min_fact and r["fact"] < args.min_fact:
        print(f"Below the limit of {args.min_fact:.0%}", file=sys.stderr)
        return 1
    return 0


def eval_llm(args: argparse.Namespace, split: str) -> LLM:
    """A live model that records its replies, or the recording alone."""
    live = make_llm(settings_from(args))
    path = RECORDINGS / f"{split}-{file_name(live)}.jsonl"
    return Cassette(path, None if args.replay else live, live.name)


def file_name(llm: LLM) -> str:
    return llm.name.replace(":", "-").replace("/", "-")


def cmd_eval_answers(args: argparse.Namespace) -> int:
    agent = args.agent or args.split.endswith("agent")
    llm = eval_llm(args, args.split)
    box = open_box(args, llm)
    box.rag.cache = box.rag.memory = None
    questions: list[Question] = load_questions(args.questions, args.split)
    if args.kind:
        questions = [q for q in questions if q.kind == args.kind]
    if args.part:
        part, parts = map(int, args.part.split("/"))
        questions = questions[part - 1 :: parts]
    ask: Any = box.agent.ask if agent else box.rag.ask
    if args.no_retrieval:
        ask = closed_book(llm, box.profile.name)
    began = time.perf_counter()

    def show(row: dict[str, Any], answer: Answer) -> None:
        line = f"{row['grade']:9} {row['id']} {row['question']}  ->  {row['answer'][:110]!r}"
        print(line, file=sys.stderr, flush=True)
        if args.trace and row["grade"] != "right":
            print_steps(box, answer.trace_id)

    report = eval_answers(questions, ask, show)
    print(report.table())
    print_checks(report)
    print(f"\n{llm.name}, {len(questions)} questions, {time.perf_counter() - began:.0f} s")
    if args.save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        mode = "agent" if agent else "rag"
        saved = {"split": args.split, "mode": mode, "model": llm.name, "rows": report.rows}
        (RESULTS / f"{args.split}-{file_name(llm)}.json").write_text(
            json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
    right, total = report.rate()
    return 1 if args.min_right and right / total < args.min_right else 0


def print_steps(box: Glassbox, trace_id: str) -> None:
    """What the model wrote and what the tools gave, one line each."""
    trace = box.traces.get(trace_id)
    for span in trace["spans"] if trace else []:
        said = span["attrs"].get("reply") or span["attrs"].get("result")
        if isinstance(said, str):
            print(f"    {span['name']}: {' '.join(said.split())[:400]}", file=sys.stderr)


def print_checks(report: Report) -> None:
    answered = [r for r in report.rows if r["status"] == "answered"]
    for flag, label in ((True, "passed the checks"), (False, "flagged by the checks")):
        group = [r for r in answered if r["verified"] is flag]
        if group:
            right = sum(r["grade"] == "right" for r in group)
            print(f"\nAnswers {label}: {len(group)}, of which right: {right}")


def closed_book(llm: LLM, name: str) -> Any:
    """The same model without any documents: the baseline that RAG has to beat."""
    from .llm import drain
    from .rag import UNKNOWN
    from .types import Message

    def ask(question: str) -> Answer:
        prompt = (
            f"This is about {name}. Answer in one sentence. "
            f"If you don't know, reply with exactly: I DON'T KNOW\n\n{question}"
        )
        text = drain(llm.stream([Message("user", prompt)], max_tokens=100)).text.strip()
        unknown = "don't know" in text.lower().replace("\u2019", "'")
        return Answer(UNKNOWN if unknown else text, "unknown" if unknown else "answered", question)

    return ask


def cmd_demo(args: argparse.Namespace) -> int:
    """Build a copy of the page that plays back recorded answers and needs no server."""
    from .demo import build

    name = make_llm(settings_from(args)).name
    replies = Cassette(Path("-"), name=name)
    for split in SPLITS:
        path = RECORDINGS / f"{split}-{file_name(replies)}.jsonl"
        if path.exists():
            replies.read(path)
    box = open_box(args, replies)
    box.rag.cache = box.rag.memory = None
    tests = {s: load_questions(args.questions, s) for s in ("test", "test-agent")}
    print(f"{build(box, tests, args.out)} recorded questions in {args.out}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    """Show how the relevance threshold splits answerable questions from the others."""
    box = open_box(args)
    rows = []
    for q in load_questions(args.questions, "practice"):
        pipeline = RagPipeline(box.base, box.llm, box.rag.reranker)
        from .trace import Trace

        hits = pipeline._retrieve(q.question, box.base.snapshot, Trace("tune", q.id))
        rows.append((hits[0].score, q.answerable, q.question))
    for score, answerable, question in sorted(rows):
        print(f"{score:7.2f}  {'answerable' if answerable else '-':10}  {question}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """HNSW against exact search, on clustered random vectors."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(100, args.dim))
    points = centres[rng.integers(100, size=args.size + 200)] + 0.6 * rng.normal(
        size=(args.size + 200, args.dim)
    )
    points = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    data, queries = points[: args.size], points[args.size :]
    began = time.perf_counter()
    graph = HNSW(args.dim)
    for vector in data:
        graph.add(vector)
    print(f"{args.size:,} vectors of {args.dim}, built in {time.perf_counter() - began:.1f} s\n")
    flat = FlatIndex(data)
    truth = [{i for i, _ in flat.search(q, 10)} for q in queries]
    print("| Beam width | Recall@10 | Vectors compared | Share of all |\n|---|---|---|---|")
    for ef in (10, 20, 40, 80, 160):
        graph.comparisons = 0
        found = [{i for i, _ in graph.search(q, 10, ef)} for q in queries]
        recall = np.mean([len(a & b) / 10 for a, b in zip(found, truth, strict=True)])
        compared = graph.comparisons / len(queries)
        print(f"| {ef} | {recall:.3f} | {compared:,.0f} | {compared / args.size:.1%} |")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    env = os.environ.get
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus", type=Path, default=Path(env("GLASSBOX_CORPUS", "corpus")))
    common.add_argument("--state", type=Path, default=Path(env("GLASSBOX_STATE", "state")))
    common.add_argument(
        "--provider", choices=["ollama", "claude"], default=env("GLASSBOX_PROVIDER", "ollama")
    )
    common.add_argument("--model", default=env("GLASSBOX_MODEL", ""))
    common.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))

    parser = argparse.ArgumentParser(prog="glassbox", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name: str, run: Any, about: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, parents=[common], help=about, description=about)
        sub.set_defaults(run=run)
        return sub

    ask = command("ask", cmd_ask, "Ask one question")
    ask.add_argument("question")
    ask.add_argument("--agent", action="store_true", help="let the model use tools")
    ask.add_argument("--trace", action="store_true", help="show each step and its time")
    serve = command("serve", cmd_serve, "Start the web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    command("mcp", cmd_mcp, "Serve the tools over MCP, on standard input and output")
    retrieval = command(
        "eval-retrieval", cmd_eval_retrieval, "Measure search. Needs no language model"
    )
    retrieval.add_argument("--split", default="test", choices=["practice", "test"])
    retrieval.add_argument("--min-fact", type=float, default=0)
    answers = command("eval-answers", cmd_eval_answers, "Measure answers")
    answers.add_argument("--split", default="test", choices=SPLITS)
    answers.add_argument("--replay", action="store_true", help="use recorded replies only")
    answers.add_argument(
        "--no-retrieval", action="store_true", help="the model alone, as a baseline"
    )
    answers.add_argument("--agent", action="store_true", help="answer with the agent")
    answers.add_argument("--trace", action="store_true", help="show the steps of wrong answers")
    answers.add_argument("--kind", help="only this kind of question")
    answers.add_argument("--part", help="only a share of the questions, such as 1/4")
    answers.add_argument(
        "--min-right", type=float, default=0, help="fail below this share, such as 0.7"
    )
    answers.add_argument("--save", action="store_true", help=f"write the results to {RESULTS}")
    demo = command("demo", cmd_demo, "Build the page with recorded answers, as a static site")
    demo.add_argument("--out", type=Path, default=Path("dist/demo"))
    command("tune", cmd_tune, "Show relevance scores for the practice questions")
    bench = command("bench", cmd_bench, "Compare HNSW with exact search")
    bench.add_argument("--size", type=int, default=5000)
    bench.add_argument("--dim", type=int, default=64)
    args = parser.parse_args(argv)
    result: int = args.run(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
