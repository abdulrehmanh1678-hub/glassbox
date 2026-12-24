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
ollama pull qwen2.5:3b
glassbox serve
```

Open http://127.0.0.1:8000. The first start downloads two small search models.

Without a page:

```bash
glassbox ask "How much spare fuel must a field party carry?" --trace
glassbox ask "How many trips used Petrel?" --agent
```

With Docker: `docker compose up`. It downloads the language model too (about 2 GB).

**With Claude instead of a local model** (paid):

```bash
pip install -e ".[claude]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
glassbox serve --provider claude
```

This path is tested against a stand-in for the API, not with real calls. The default model, Claude Opus 5.6, needs 30-day data retention. If it declines a question, the request falls back to another Claude model. Email addresses, phone numbers and card numbers are hidden before text leaves your computer.

## What happens to a question

```mermaid
flowchart LR
  Q[Question] --> C{Similar one<br>in the cache?}
  C -- yes --> A[Answer]
  C -- no --> K[Keyword search] & V[Vector search]
  K & V --> F[Fuse rankings] --> R[Rerank] --> E{Relevant<br>enough?}
  E -- no --> W[Rewrite the query,<br>search once more] --> P
  E -- yes --> P[Build prompt] --> G[Model writes a quote,<br>then the answer] --> X[Checks in code] --> A
```

The model must first copy the line that answers the question, then say whether it answers it, and only then write. On the practice questions that raised qwen2.5:3b from 15 to 18 right out of 20. Asked to decide first, it said "not in the sources" too often.

In agent mode the model chooses between searching, SQL on the station's records, and a calculator. Here it guessed `200 * 7`. The code refused, because no source had mentioned 200, so it looked the number up.

![The agent's steps, with a refused calculation in red](docs/agent.jpg)

## Where each idea lives

| Idea | File |
|---|---|
| Chunking by structure, tables as "column: value", superseded documents | [ingest.py](src/glassbox/ingest.py) |
| BM25 and an HNSW vector index from scratch | [index.py](src/glassbox/index.py) |
| Embeddings and cross-encoder reranking | [embed.py](src/glassbox/embed.py) |
| Rank fusion, diversity (MMR), multi-query, HyDE | [retrieve.py](src/glassbox/retrieve.py) |
| The RAG pipeline: structured output, citations, checks, corrective retry | [rag.py](src/glassbox/rag.py) |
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

Point it at a folder of Markdown, text, HTML or PDF files, with any CSV tables in a `data` folder inside it:

```bash
glassbox serve --corpus path/to/folder
```

The prompts and the start page talk about a research station, so change those too (`rag.py`, `agent.py`, `static/`). The relevance limit was set for this handbook. `glassbox tune` shows the scores to choose a new one from.

## Limits

- There are no accounts. It listens on your computer only, and shouldn't be put on the internet as it is.
- Screening for prompt injection catches known patterns, not every attack. The real protection is that every tool can only read.
- A 3B model makes mistakes. Read the highlighted source before relying on an answer.

## Development

```bash
pip install -e ".[dev]"
pytest -n auto
ruff check . && mypy
```

[MIT licence](LICENSE)
