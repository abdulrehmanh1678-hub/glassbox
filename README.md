# glassbox

[![CI](https://github.com/abdulrehmanh1678-hub/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrehmanh1678-hub/glassbox/actions/workflows/ci.yml)

A complete language model application where you can see every step: retrieval, prompts, tools, checks and timings. It answers questions about the handbook of an invented Antarctic station, so no model can know the answers by heart.

It runs free on your own computer with [Ollama](https://ollama.com). Search, the agent loop, the evaluation and a small transformer are written from scratch, without an LLM framework.

**[Try it in your browser](https://abdulrehmanh1678-hub.github.io/glassbox/)**. That page plays back recorded answers with all their steps, and the small transformer runs in it for real.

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

The questions below were written after the first version and before any change to it, and none of them was used to choose a prompt or a setting. That was done on 103 practice questions. Code grades the answers, not another model. "Before" is [the first version](https://github.com/abdulrehmanh1678-hub/glassbox/tree/b41686488acdc05fba3fd171997f71929dd8d725), asked the same questions on the same kind of machine: GitHub's, with 4 cores and no graphics card.

**Handbook questions (80)**

| Kind | `qwen2.5:3b` before | `qwen2.5:3b` now | `qwen3:4b-instruct` before | `qwen3:4b-instruct` now |
|---|---|---|---|---|
| Direct | 19 of 20 | 20 of 20 | 15 of 20 | 20 of 20 |
| Asked in other words | 15 of 20 | 11 of 20 | 7 of 20 | 17 of 20 |
| Old and new policy disagree | 6 of 6 | 3 of 6 | 5 of 6 | 6 of 6 |
| Needs two sections | 8 of 20 | 10 of 20 | 3 of 20 | 17 of 20 |
| Not in the handbook | 9 of 14 | 10 of 14 | 13 of 14 | 13 of 14 |
| **All** | **57 of 80** | **54 of 80** | **43 of 80** | **73 of 80** |

**Agent, for questions that need the records or arithmetic (30)**

| Kind | `qwen2.5:3b` before | `qwen2.5:3b` now | `qwen3:4b-instruct` before | `qwen3:4b-instruct` now |
|---|---|---|---|---|
| Records (SQL) | 9 of 10 | 7 of 10 | 10 of 10 | 10 of 10 |
| Arithmetic | 5 of 10 | 4 of 10 | 9 of 10 | 9 of 10 |
| Records and handbook | 3 of 10 | 3 of 10 | 7 of 10 | 8 of 10 |
| **All** | **17 of 30** | **14 of 30** | **26 of 30** | **27 of 30** |

`qwen2.5:3b` was the default before. `qwen3:4b-instruct` answers better, and its Apache 2.0 licence allows commercial use, which the research licence of `qwen2.5:3b` doesn't.

**Search** (the 66 answerable handbook questions, without a language model)

| Search | Recall@k | MRR | nDCG | Fact in the text |
|---|---|---|---|---|
| Keywords only | 0.96 | 0.89 | 0.90 | 91% |
| Vectors only | 0.92 | 0.94 | 0.91 | 88% |
| Both, fused | 0.96 | 0.95 | 0.94 | 91% |
| Both, fused, reranked | 0.95 | 0.97 | 0.95 | 91% |
| Reranked, following names | 0.95 | 0.97 | 0.95 | 92% |

**HNSW** on 3,000 clustered random vectors finds 99.4% of the true top 10 while comparing 5.8% of them.

### What the numbers say

- **The gain needs the new code and the new model together.** With the first version, `qwen3:4b-instruct` declined 35 of the 80 questions. The likely reason is the order of the form: Ollama makes this model fill it in alphabetically, so it had to say whether it found the answer before it had copied a quote.
- **With the old model nothing improved.** It got 54, against 57 before, although it went from 55 to 72 on the 78 practice questions. What was tuned there didn't carry over. It often copies the right line and then says that the line doesn't answer the question.
- **The agent got better because of the model.** With `qwen3:4b-instruct` the new prompts and tools brought one more question, with `qwen2.5:3b` three fewer. Another change, searching before the model's first step, looked worse on the practice questions and was dropped.
- **The checks say more about a better model.** With `qwen3:4b-instruct`, 60 answers passed them and 59 of those were right. Of the 3 that were flagged, 1 was right. With `qwen2.5:3b`, 42 of the 49 that passed were right. For the agent they are too strict: all 17 answers that passed were right, but so were 10 of the 13 that were flagged.
- **Some mistakes are still bad ones.** Asked how many women are in the winter crew, it guessed from first names. The checks flagged that. Asked how long a medical plane takes in January, it said "zero hours", and that passed.
- Following names brought the missing fact into the text for 98% of the practice questions, up from 89%. On the questions above it was 92%, up from 91%.
- An answer took 23 seconds on average, and the agent took 56.
- One question is 1.25 points here, so a difference of two or three means little.

Repeat them:

```bash
glassbox eval-retrieval                          # no language model needed
glassbox eval-answers --replay                   # grades the recorded replies
glassbox eval-answers --trace                    # asks the model, and shows the steps of wrong answers
glassbox eval-answers --split test-agent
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

CI builds it on every push, opens it in a browser on a desktop and a phone, and puts it [online](https://abdulrehmanh1678-hub.github.io/glassbox/). In a copy of this repository, that starts once GitHub Pages is set to deploy from GitHub Actions.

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
