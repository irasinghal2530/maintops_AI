# MaintOps AI

An evidence-grounded assistant for industrial motor maintenance.

- **Stage 1, knowledge engine:** a retrieval-augmented generation (RAG) pipeline that answers
  questions from manufacturer manuals, cites the manual, section and page behind every
  statement, and says so when the manuals don't contain the answer.
- **Stage 2, tools:** a single tool-calling agent that also reads a (simulated) equipment
  registry, sensor history and maintenance records, computes statistics with deterministic
  code, and drafts work orders for approval. See [Stage 2](#stage-2-tools-and-a-tool-calling-agent).

Stage 3 adds a stateful investigation workflow with human approval; Stage 4 production engineering.

## Project layout

```
src/maintops_ai/
  cli.py          the one command line entry point: maintops-ai <command>
  config.py       paths, manuals, models and limits
  llm.py          Gemini retries and the reply cache, shared by RAG and the agent
  rag/            knowledge engine: retriever, generator
    ingestion/    parser, chunker, embedder and a validator for each
  tools/          equipment tools: registry, sensors, analytics, incidents, work orders
  equipment/      simulated plant database and its builder
  agent/          tool-calling agent, toolbox, and manual_search (the bridge to RAG)
  evaluation/     retrieval, answers, agent and anomaly scoring; never used at runtime
```

`rag/` and `tools/` never import each other: they meet only in `agent/`.
`tests/test_architecture.py` enforces this, and that importing the agent doesn't load PyTorch.

## How it works

```
PDF manuals ─► parse (Docling) ─► section-aware chunks ─► dense + sparse vectors (Qdrant)

question ─► filter by manual ─► dense + BM25 search ─► RRF fusion ─► Gemini answer with [n] citations
```

| Step | Module | What it does |
|---|---|---|
| Parse | `rag/ingestion/parser.py` | Docling PDF parsing, with fixes for two-column page order and tables of contents |
| Chunk | `rag/ingestion/chunker.py` | One chunk per section (max 1,500 chars); large tables split into row groups that repeat the header; manufacturer, document code and revision copied onto every chunk |
| Embed | `rag/ingestion/embedder.py` | `BAAI/bge-small-en-v1.5` dense vectors and `Qdrant/bm25` sparse vectors, stored in local Qdrant |
| Retrieve | `rag/retriever.py` | `dense`, `sparse`, `hybrid` (reciprocal rank fusion, k=2) or `hybrid_rerank` (cross-encoder); a question about several manuals searches each one separately |
| Answer | `rag/generator.py` | `gemini-2.5-flash`, temperature 0, answers only from the numbered excerpts, cites each sentence, replies with a fixed sentence when the excerpts don't hold the answer |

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
uv run maintops-ai ingest          # parse (slow: Docling), chunk, embed; validates each step
uv run maintops-ai ingest chunk    # or one step: parse, chunk or embed

uv run maintops-ai ask "What should I do if the motor fails to start?"
uv run maintops-ai search "motor fails to start"    # retrieved chunks only, no LLM
```

`uv run maintops-ai ingest --check` validates existing output without rebuilding it.
Unit tests: `uv run pytest`.

**Production install:** `uv sync --no-default-groups` leaves out Docling and pytest, which
answering questions doesn't need. Set `MAINTOPS_DATA_DIR` if `data/` lives outside the repository.

## Evaluation

```bash
uv run maintops-ai eval retrieval     # all four retrieval methods
uv run maintops-ai eval answers --measure                  # recall@5, MRR@10, correctness, latency, cost
uv run maintops-ai eval answers --measure --save-baseline  # the same, kept to compare later runs with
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
  searching is planned with the Stage 3 query rewriting.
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

The agent evaluation does the same with every model turn in `data/eval/agent_cache.jsonl`,
keyed by the whole conversation so far. A prompt change invalidates all of it, so each
full agent run costs about 50 requests.

## Stage 2: tools and a tool-calling agent

**All equipment data is synthetic.** `equipment/simulate.py` builds a SQLite database of 8
motors (real ABB and Baldor type designations, so the right manual applies, but approximate
ratings and invented alarm limits), 30 days of hourly readings, 14 past incidents and an empty
work-order table. The seed is fixed, so every build is identical.

| Motor | Scenario (ground truth, hidden from the tools) |
|---|---|
| M-101, M-103, M-108 | Healthy, with a few harmless one-hour spikes (restarts, a knock) |
| M-102 | Overload: load creeps up from day 18, current goes above rated |
| M-104 | Cooling restriction: from day 16 the winding heats more at the same load |
| M-105 | Bearing wear: from day 12 vibration and bearing temperature rise |
| M-106 | Sensors offline after day 22 |
| M-107 | No condition monitoring fitted |

```
question ─► Gemini (function calling) ─► tool call ─► Pydantic validation ─► Python / SQL (read-only)
                ▲                                                                  │
                └────────────────────── structured result ◄────────────────────────┘
```

| Tool | Input → output |
|---|---|
| `get_equipment` | motor ID → model, ratings, alarm limits, applicable manual |
| `get_sensor_history` | motor ID, signals, days → hourly readings (≤ 3 days) or daily mean and max |
| `analyze_sensor_trends` | motor ID, signals, days → mean/min/max/latest, slope per day, hours above limit, drift |
| `find_similar_incidents` | symptoms (+ motor) → past incidents ranked by shared symptoms, same model first |
| `search_manuals` | question (+ motor or manual) → hybrid-search excerpts from that motor's manual |
| `draft_work_order` | problem, actions, evidence → a draft marked *pending approval*; nothing is saved |

Design choices:

- **The LLM never calculates or touches the database.** It picks tools and arguments; Pydantic
  rejects bad arguments (wrong ID format, a 365-day window, unknown signals) before anything
  runs; the database is opened read-only; signal names come from a fixed list, never free text.
- **Failures are results, not exceptions.** An unknown motor, a motor without sensors or
  sensors that went offline come back as `{"error": ...}` with what *is* known (the valid IDs,
  the time and values of the last reading), so the agent can say what's missing.
- **Bounded runs.** At most 8 model calls and 10 tool calls per question; the trace of every
  call is returned with the answer.
- **One agent, no specialists yet.** As the blueprint advises; the evaluation below gives the
  baseline any multi-agent design must beat.

```bash
uv run maintops-ai simulate          # build data/equipment/maintops.db
uv run maintops-ai agent "Motor M-104 is overheating. Investigate the possible causes."
uv run maintops-ai eval anomaly      # anomaly detector comparison
uv run maintops-ai eval agent        # agent evaluation (or pass question IDs)
```

### Anomaly detection: threshold vs trend vs Isolation Forest

Scored against the simulation's ground truth (3 faults, 3 healthy motors, after a 7-day baseline):

| Detector | Faults found | Mean delay after fault start | Healthy motors with false alarms | Hour precision | Hour recall |
|---|---|---|---|---|---|
| threshold (above alarm limit) | 3/3 | 246 h | 3/3 | 0.97 | 0.20 |
| **trend** (24 h rolling median vs own first week, 6σ) | 3/3 | 67 h | **0/3** | **1.00** | **0.81** |
| Isolation Forest (fitted on first week) | 3/3 | **25 h** | 3/3 | 0.81 | 0.46 |

The tools use threshold + trend. Thresholds alone catch faults ~10 days late and fire on
harmless spikes; the trend detector catches them days before any limit is crossed with no
false alarms. A rolling *median* matters: with a rolling mean, one vibration knock on a
healthy motor raised 64 hours of false alarms. Isolation Forest is fastest but raised false
alarms on every healthy motor, so it isn't used. This is 3 synthetic faults: it shows how the
methods behave on these scenarios, not how they would on a real plant.

### Agent evaluation

24 hand-checked questions in `data/eval/agent_questions.json`, expected values taken from the tools:

| Kind | Count | Example |
|---|---|---|
| manual | 5 | "Normal ambient temperature range for ABB motors?" (one unanswerable) |
| equipment | 3 | "Which manual applies to M-105?" |
| analysis | 6 | "Max winding temperature of M-104 in the last 7 days, and when?" |
| incidents | 2 | "What caused earlier overload trips on M-102?" |
| investigation | 3 | "M-104 is overheating. Investigate." |
| work_order | 2 | "Check M-105's vibration and draft a work order." |
| missing | 4 | unknown motor, motor without sensors, sensors offline, a signal that isn't measured |

Each answer is scored on:
- **tools:** every required tool succeeded, and manual-only questions used no equipment tools
- **correct:** every expected fact is present, or for missing data, the answer says so
- **grounded:** every number in the answer appears in a tool result

**Results** (27 Dec 2026, `gemini-2.5-flash`):

| Check | Result | Target |
|---|---|---|
| Tool selection, incl. manual vs equipment routing | 24/24 (100%) | ≥ 90% |
| Correct | 23/24 (96%) | ≥ 80% |
| Grounded: no number missing from the tool results | 23/24 (96%) | ≥ 90% |
| Missing data reported, not guessed | 4/4 | 100% |
| Tool calls per question | 2.0 | |

The one failure (S4) is the agent doing arithmetic: asked for the mean bearing temperature
before the last week, it averaged daily means itself and got 48.6 °C instead of the 49.4 °C
that `analyze_sensor_trends` returns. The grounding check is what caught it.

### What the agent evaluation changed

The first run scored 92% tool selection, 84% correct and 75% on missing data. Going through
every failure:

- **Agent errors, fixed in the tools or prompt:**
  - It reported the highest *daily mean* (95.9 °C) as the maximum (134.7 °C); daily history now
    gives the daily max too.
  - For an offline motor it invented a "last" bearing temperature of 74.1 °C (the real maximum
    is 55.1 °C); the tool now returns the real last values with the error.
  - It answered "oil pressure?" with the manuals' not-found sentence instead of saying the
    signal isn't measured.
  - It showed work-order drafts without saying they need approval, and once wrote a draft
    itself instead of calling the tool.
- **Grader errors, fixed in the grader:** "pp. 30-33" was read as −33; markdown such as
  `` `1` hour `` hid a fact; an expected "unknown motor" tool error was marked a tool failure;
  two correct "nothing abnormal" phrasings weren't in the accepted wordings.
- **Kept strict:** numbers the agent derives itself ("the 23 days before", "100% rated load")
  count as ungrounded, even when right, because calculations belong in the tools.

### Stage 2 limitations

- **Run-to-run variation.** At temperature 0 the same question can still take a different
  path: S4 passed in two runs and failed in another. 24 questions are too few to separate a
  real change from that noise; repeated runs per question are needed before comparing designs.
- **Phrase-matched "nothing wrong" answers.** Answers that should say "no data" or "no
  anomalies" are checked against a list of wordings, which needed widening twice.
- **The agent can still do arithmetic.** The prompt forbids it and the grader catches it, but
  only a verification step that rejects ungrounded numbers at run time would prevent it (Stage 3).
- **Incident search is word overlap.** Fine for 14 records; a larger history needs embeddings.
- **Synthetic data only.** Faults are smooth and noise is Gaussian; real sensor data has gaps,
  drift, sensor faults and operating-mode changes these scenarios don't cover.
