# MaintOps AI

An evidence-grounded assistant for industrial motor maintenance. Stage 1 is the knowledge
engine: a retrieval-augmented generation (RAG) pipeline that answers questions from
manufacturer manuals, cites the manual, section and page behind every statement, and says
so when the manuals don't contain the answer.

Later stages add equipment data and tools (Stage 2), a stateful investigation workflow with
human approval (Stage 3) and production engineering (Stage 4).

## How it works

```
PDF manuals ─► parse (Docling) ─► section-aware chunks ─► dense + sparse vectors (Qdrant)

question ─► filter by manual ─► dense + BM25 search ─► RRF fusion ─► Gemini answer with [n] citations
```

| Step | Module | What it does |
|---|---|---|
| Parse | `ingestion/parser.py` | Docling PDF parsing, with fixes for two-column page order and tables of contents |
| Chunk | `chunking/chunker.py` | One chunk per section (max 1,500 chars); large tables split into row groups that repeat the header; manufacturer, document code and revision copied onto every chunk |
| Embed | `embedding/embedder.py` | `BAAI/bge-small-en-v1.5` dense vectors and `Qdrant/bm25` sparse vectors, stored in local Qdrant |
| Retrieve | `retrieval/retriever.py` | `dense`, `sparse`, `hybrid` (reciprocal rank fusion, k=2) or `hybrid_rerank` (cross-encoder); a question about several manuals searches each one separately |
| Answer | `generation/generator.py` | `gemini-2.5-flash`, temperature 0, answers only from the numbered excerpts, cites each sentence, replies with a fixed sentence when the excerpts don't hold the answer |

Answers use `hybrid` retrieval: it is the only method that found the answer for every
single-manual question (see results).

## Manuals

| Source id | Manual | Revision |
|---|---|---|
| `maint_data` | ABB, *Low voltage motors: Installation, operation, maintenance and safety manual* (3GZF500730-85), IEC frames 56–500 | Rev H, 06-2022 |
| `baldor_mn431` | Baldor-Reliance (ABB), *RPM AC Inverter Duty Motors, L400 Frames, Vertical Mounting, Top Drive*, MN431 | October 2019 |

The PDFs are not in the repository (`data/` is ignored). Download them from the ABB
documentation portal and the [Baldor download center](https://www.baldor.com/mvc/DownloadCenter/Files/MN431),
save them as `data/raw/manuals/maint_data.pdf` and `data/raw/manuals/baldor_mn431.pdf`, and
describe any new manual in `MANUALS` in `config.py`.

## Setup and running

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Put a Gemini API key in
`maintops-ai/.env` as `GEMINI_API_KEY=...` (the free tier is enough).

```bash
uv sync
uv run python -m maintops_ai.ingestion.parser        # PDFs -> data/processed (slow: Docling)
uv run python -m maintops_ai.chunking.chunker        # -> data/chunks
uv run python -m maintops_ai.embedding.embedder      # -> data/vector_db

uv run python -m maintops_ai.generation.generator "What should I do if the motor fails to start?"
```

Each stage has a validator (`ingestion.validator`, `chunking.chunk_validator`,
`embedding.embedding_validator`). Unit tests for the evaluation logic: `uv run pytest`.

## Evaluation

```bash
uv run python -m maintops_ai.retrieval.retrieval_validator     # all four retrieval methods
uv run python -m maintops_ai.generation.answer_validator       # answers from the LLM
```

### Question set

90 hand-checked questions in `data/eval/retrieval_questions_expanded.json`:

| Kind | Count | What it tests |
|---|---|---|
| single | 72 (50 ABB, 22 Baldor) | Facts, numerical limits, table lookups, troubleshooting charts, paraphrased symptoms and bare keywords or part numbers, from one manual |
| comparison | 8 | The same topic in both manuals, e.g. storage temperature, grease mixing, protective conductor size |
| unanswerable | 10 | 4 questions that the *other* manual answers (e.g. sound level asked of the Baldor manual), 4 other motor questions neither manual covers, 2 off-topic |

Each answerable question has:

- `answer_text`: the wording in the manual that holds the answer. A retrieved chunk counts
  only if it contains this text (ignoring case and spacing); a chunk that is merely on the
  right page does not. Comparisons need one such chunk from each manual.
- `answer_facts`: the values a correct answer must contain, e.g. `["67 000", "42 000"]`.
  Thousands separators, spacing, dashes and LaTeX markup are ignored when comparing.

### Results (27 Dec 2026)

**Retrieval** (80 answerable questions, top 5; comparisons get the top 5 of each manual):

| Method | Hit rate | MRR | Single | Comparison |
|---|---|---|---|---|
| dense | 86% | 0.71 | 63/72 | 6/8 |
| sparse (BM25) | 92% | 0.81 | 67/72 | 7/8 |
| **hybrid (RRF)** | **98%** | 0.80 | **72/72** | 6/8 |
| hybrid + rerank | 96% | **0.85** | 70/72 | 7/8 |

Dense search misses exact terms (document codes, "480,000 Dm x n"); BM25 misses paraphrases
("damp air turning into droplets" for condensation). Hybrid gets both. Reranking puts the
right chunk higher on average but drops two chunks that hybrid found.

**Answers** (hybrid retrieval, `gemini-2.5-flash`):

| Check | Result |
|---|---|
| Grounded: cites a chunk that holds the expected answer | 78/80 (98%) |
| Correct: contains every expected fact | 78/80 (98%) |
| Refused all 10 unanswerable questions with the not-found reply | 10/10 |
| By kind | single 72/72 grounded and correct; comparison 6/8 |

Both failures are comparison questions where retrieval missed one manual's chunk.

### What the evaluation changed

- **Counting a hit by page overstated retrieval.** Before `answer_text`, any chunk on the
  expected page counted. On five questions the chunk that had been counted held no answer:
  one became a miss and four dropped in rank.
- **Comparison questions lost one manual.** Searched together, the two manuals' cover pages
  (which match "ABB" and "Baldor") took places in the top 5 and pushed one answer out:
  5/8 comparisons with hybrid. Searching each manual separately raised that to 6/8 (7/8
  with reranking) without changing any single-manual result.
- **Two "wrong" answers were grader errors.** The model wrote `50 $mm^2$`, so the fact check
  now ignores LaTeX markup, and one expected fact asked for more than its question did.

## Known limitations

- **Comparisons are the weakest case (6/8).** Within each manual the manufacturer names in
  the question still match cover and contents pages. Removing them from the query before
  searching is planned with the Stage 2 query planning.
- **All-or-nothing refusals.** When only one manual's chunk was found, the model refused the
  whole comparison instead of answering the half it had evidence for.
- **LaTeX in answers.** Gemini sometimes writes units as `$mm^2$`; a UI must render or strip it.
- **Parsing quirks in MN431.** Some "Caution:" labels are split from their text, and a few
  chunks have the wrong section heading (the air-flow table and troubleshooting chart sit
  under "Renewal Parts"). The text is intact, but citations show the wrong section.
- **Fact checks are string matches.** They catch wrong or missing values, not a correct
  value attached to the wrong condition. An LLM judge or human review is the next step for that.
- **Small, hand-built set.** 90 questions written by one person against two manuals; the
  scores are a baseline for comparing changes, not a claim about field performance.

## Rate limits and the LLM cache

The answer evaluation saves every LLM reply in `data/eval/llm_cache.jsonl`, keyed by model,
system prompt and full prompt. Re-running only calls the API for prompts that changed, so
re-scoring after a grader change is free. If the free tier's daily quota runs out, the run
stops, saves what it has, and continues from the cache next time.
