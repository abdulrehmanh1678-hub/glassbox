# glassbox

[![CI](https://github.com/abdulrehmanh1678-hub/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrehmanh1678-hub/glassbox/actions/workflows/ci.yml)

A complete language model application where you can see every step: retrieval, prompts, tools, checks and timings. It answers questions about the handbook of an invented Antarctic station, so no model can know the answers by heart.

It runs free on your own computer with [Ollama](https://ollama.com). Search, the agent loop, the evaluation and a small transformer are written from scratch, without an LLM framework.

![An answer beside its checks and sources, with the supporting quote highlighted](docs/answer.jpg)

## Quick start

You need Python 3.12 or newer, and Ollama.

```bash
git clone https://github.com/abdulrehmanh1678-hub/glassbox
cd glassbox
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
ollama pull qwen3:4b-instruct    # 2.5 GB, Apache 2.0 licence
glassbox serve
```

Open http://127.0.0.1:8000. The first start downloads two small search models.

Without a page:

```bash
glassbox ask "How much spare fuel must a field party carry?" --trace
glassbox ask "How many trips used Petrel?" --agent
```

With Docker: `docker compose up`. It downloads the language model too (about 2.5 GB).

**With Claude instead of a local model** (paid):

```bash
pip install -e ".[claude]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
glassbox serve --provider claude
```

This path is tested against a stand-in for the API, not with real calls. The default model, Claude Opus 5.6, needs 30-day data retention. If it declines a question, the request falls back to another Claude model. Email addresses, phone numbers and card numbers are hidden before text leaves your computer.

## What happens to a question

```mermaid
flowchart TD
  Q[Question] --> C{Similar one<br>in the cache?}
  C -- yes --> A[Answer]
  C -- no --> K[Keyword search] & V[Vector search]
  K & V --> F[Fuse rankings] --> R[Rerank] --> E{Relevant<br>enough?}
  E -- no --> W[Rewrite the query,<br>search once more] --> L
  E -- yes --> L[Follow names to<br>where they are explained] --> P[Build prompt]
  P --> G[Model writes a quote,<br>then the answer] --> X{Checks<br>in code}
  X -- "something is missing,<br>once" --> G
  X --> A
```

**Following names.** "Who leads the fire team, by name?" needs two documents. One says that the head mechanic leads it, the other that Bram Okafor is the head mechanic, and the second shares no word with the question. So table rows, headings and sentences like "X is the Y" become entries in an index of names. When a passage uses one of those names, the passage and the entry are scored together against the question, and the pairs that answer it better than the passage alone go to the model side by side.

**Quote first.** The model must first copy the line that answers the question, then say whether it answers it, and only then write. The fields are numbered (`1_quote`, `2_answered`, `3_answer`) for a reason: some models in Ollama fill in a form in alphabetical order, whatever order you ask for. On version 0.40.26 `qwen3:4b-instruct` did, while `qwen2.5:3b` and `llama3.2:3b` kept the order. Without the numbers, "answer" would come before "quote", and the model would answer before it has looked.

**A second look.** Code compares the answer with the question and the sources. If a name, a number or a year was asked for and the answer has none, or it has a number that the sources lack, the model is told so and tries once more. It may also take its answer back.

In agent mode the model chooses between searching, SQL on the station's records, and a calculator. Here it doubled 86 km in its head and asked for `172 / 22`. The code refused, because no source mentions 172, so it wrote out the whole sum.

![The agent's steps, with a refused calculation in red](docs/agent.jpg)

## Where each idea lives

| Idea | File |
|---|---|
| Chunking by structure, tables as "column: value", superseded documents | [ingest.py](src/glassbox/ingest.py) |
| BM25 and an HNSW vector index from scratch | [index.py](src/glassbox/index.py) |
| Embeddings and cross-encoder reranking | [embed.py](src/glassbox/embed.py) |
| Rank fusion, diversity (MMR), multi-query, HyDE | [retrieve.py](src/glassbox/retrieve.py) |
| Following names from one document to another | [links.py](src/glassbox/links.py) |
| The RAG pipeline: structured output, corrective retry, second look, odds of each word | [rag.py](src/glassbox/rag.py) |
| Checks without a model: quotes, citations, numbers, names, was the question answered | [checks.py](src/glassbox/checks.py) |
| Semantic cache | [cache.py](src/glassbox/cache.py) |
| Conversation memory: follow-up questions and rolling summaries | [memory.py](src/glassbox/memory.py) |
| Prompt injection screening, hiding personal data, link cleaning | [guard.py](src/glassbox/guard.py) |
| Agent loop with budgets, for large and small models | [agent.py](src/glassbox/agent.py) |
| Read-only tools, and the same tools over MCP | [tools.py](src/glassbox/tools.py), [mcp_server.py](src/glassbox/mcp_server.py) |
| Ollama and Claude behind one interface, recorded replies | [llm.py](src/glassbox/llm.py) |
| Tracing | [trace.py](src/glassbox/trace.py) |
| Evaluation | [evals.py](src/glassbox/evals.py), [questions](eval/questions.jsonl) |
| Byte-pair tokenizer | [lm/bpe.py](src/glassbox/lm/bpe.py) |
| Transformer: RoPE, RMSNorm, SwiGLU, KV cache | [lm/model.py](src/glassbox/lm/model.py) |
| Pretraining and LoRA fine-tuning | [lm/train.py](src/glassbox/lm/train.py), [lm/lora.py](src/glassbox/lm/lora.py) |
| Int8 quantization, inference in plain NumPy, sampling | [lm/infer.py](src/glassbox/lm/infer.py) |
| The same model in plain JavaScript | [static/tiny.js](src/glassbox/static/tiny.js) |

Multi-query, HyDE and MMR are built and tested but off by default, because the practice questions didn't need them.

## Results

All with qwen2.5:3b on a laptop. Settings were chosen on 20 practice questions, plus 5 for the agent. The questions below were run after that. They were graded by code, not by another model.

**Handbook questions (40)**

| Kind | With retrieval | Model alone |
|---|---|---|
| Direct | 10 of 12 | 0 of 12 |
| Asked in other words | 6 of 9 | 0 of 9 |
| Old and new policy disagree | 4 of 4 | 0 of 4 |
| Needs two sections | 1 of 5 | 0 of 5 |
| Not in the handbook | 9 of 10 | 10 of 10 |
| **All** | **30 of 40** | **10 of 40** |

One answer was first marked wrong because the key accepted "Tuesday" but not "Tuesdays". I corrected the key, which moved the total from 29 to 30.

**Agent**: 6 of 10 on questions that need SQL or arithmetic. On the five questions that need two sections it got 3, against 1 for plain retrieval. It is slower: usually 30 to 60 seconds, against about 15.

**Search** (the 30 answerable questions)

| Search | Recall@k | MRR | nDCG | Fact in the text |
|---|---|---|---|---|
| Keywords only | 0.98 | 0.96 | 0.96 | 97% |
| Vectors only | 0.97 | 0.98 | 0.96 | 90% |
| Both, fused | 0.97 | 0.98 | 0.96 | 97% |
| Both, fused, reranked | 0.98 | 0.98 | 0.97 | 93% |

**HNSW** on 3,000 clustered random vectors finds 99.4% of the true top 10 while comparing 5.8% of them.

### What the numbers say

- With 13 short documents, keyword search alone does as well as the full pipeline. On the practice questions the full pipeline was clearly better (100% against 87% of facts found). The test questions didn't confirm that.
- The checks in code catch invented numbers, quotes and citations, but they are weak proof that an answer is right. Of 23 answers that passed, 17 were right. Of 6 that were flagged, 4 were right.
- The usual mistake is stopping one step early, such as naming the role instead of the person.
- 40 questions is a small test. One question is 2.5 points.

Repeat them:

```bash
glassbox eval-retrieval                  # no language model needed
glassbox eval-answers --replay           # grades the recorded replies
glassbox eval-answers                    # asks the model
glassbox eval-answers --split agent
glassbox bench --size 3000
```

CI replays the recordings on every push, so a change that makes answers worse fails without needing a model.

## The small model

The Model lab page opens up a 935,040-parameter transformer that was trained from scratch on Shakespeare, in 11 minutes on a laptop processor. It shows the tokens, the attention and the odds of each next token, and it runs in NumPy.

![Tokens, next-token odds and attention for a line of Shakespeare](docs/lab.jpg)

| Loss on text it never trained on | Before | After |
|---|---|---|
| Training on Shakespeare, the part watched during training | 6.93 | 3.14 |
| Training on Shakespeare, the part kept for the end | | 3.55 |
| LoRA on *Alice in Wonderland*, 5% of the parameters | 6.47 | 3.52 |
| The LoRA model back on Shakespeare | 3.55 | 4.12 |

- Int8 weights gave the same loss as float32 to four decimals (3.5495).
- LoRA cost some Shakespeare: adapting to one text partly forgets the other.
- The tokenizer learned a piece, "INCENTIO", that only ever appeared inside VINCENTIO. The model never saw it alone in training, and it is by far the worst-predicted token in the test text. Large models have the same problem, known as glitch tokens.

Train it again with `pip install -e ".[train]"` and `python -m glassbox.lm.train --out models/tiny`.

## Use the tools from an MCP client

```bash
pip install -e ".[mcp]"
```

```json
{
  "mcpServers": {
    "glassbox": {
      "command": "/full/path/glassbox/.venv/bin/glassbox",
      "args": ["mcp", "--corpus", "/full/path/glassbox/corpus", "--state", "/full/path/glassbox/state"]
    }
  }
}
```

On Windows the command is `...\\.venv\\Scripts\\glassbox.exe`.

## Your own documents

Point it at a folder of Word, PDF, Markdown, HTML or text files. Subfolders count too. CSV tables go in a `data` folder inside it, and the agent can query them.

```bash
glassbox serve --corpus path/to/folder
```

Say what they are about in a `glassbox.toml` in that folder. The prompts and the start page use it, so there is no code to change:

```toml
title = "Ask the choir"
intro = "Rehearsals, concerts and who has the keys."
name = "the notes of a choir"   # finishes "You answer questions from excerpts of ..."

[[starters]]
question = "When do we rehearse?"
```

The limit for "nothing relevant was found" suits the handbook here. `glassbox tune` shows the scores, and `min_score` in the same file changes it.

## The page without a server

`glassbox demo` writes a static site that plays back recorded answers with all their steps, including the wrong ones. The Model lab still runs for real, because the small transformer is written out in JavaScript as well, and a test checks that both versions give the same numbers.

```bash
glassbox demo --out dist/demo
python -m http.server --directory dist/demo
```

CI builds it on every push, opens it in a browser on a desktop and a phone, and puts it online if GitHub Pages is switched on.

## Limits

- There are no accounts. It listens on your computer only, and shouldn't be put on the internet as it is.
- Screening for prompt injection catches known patterns, not every attack. The real protection is that every tool can only read.
- A small model makes mistakes. Read the highlighted source before relying on an answer.

## Development

```bash
pip install -e ".[dev]"
pytest -n auto
ruff check . && mypy
```

A changed prompt needs new recordings, or the evaluation in CI fails. `glassbox eval-answers --split test --save` makes them on your computer. The **Record** workflow makes them on GitHub's.

[MIT licence](LICENSE)
