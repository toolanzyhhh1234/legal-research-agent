# Running evaluations

[Project overview](../README.md) · [Data sources and terms](data.md)

Run these commands from the project root in a POSIX shell. Start with the smallest run and check its logs before scaling up. Model and grader calls can incur charges. The sample limit does not limit the size of a corpus download.

## Installation

You need Python 3.12+ with SQLite FTS5. Install the project in editable mode. The evaluation tasks locate the corpus, indexes and Compose files relative to the source tree.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements.lock -e '.[dev]'
python -m pytest -q
```

The default tests run offline. For a quick check before installing dependencies, run `PYTHONPATH=src python3 examples/cite.py` from the project root. The fictional opinion spans pages 100–104. The tool locates page 102 and flags page 109 as outside the opinion. It checks the page reference only.

## Model access

Copy the template once if you have no local configuration.

```bash
test -f .env || cp .env.example .env
```

| Variable | Used by |
| --- | --- |
| `META_AI_API_KEY` | The example model and optional connectivity check |
| `META_AI_BASE_URL` | The OpenAI-compatible endpoint for the example model |
| `OPENROUTER_API_KEY` | The default second judge for Track A and Track B QA |
| `COURT_LISTENER_API_KEY` | Optional Track C lookup index build only |

The following commands reproduce the model selection used in the experiment notes, subject to provider availability. Set the keys in `.env` before running them. The optional `python scripts/check_model.py` sends test requests to the configured endpoint and saves raw responses in `logs/model_check/`.

```bash
MODEL=openai-api/meta-ai/muse-ember-1.1
```

Inspect AI accepts other providers through `--model`. Adjust provider-specific flags such as `-M responses_api=true` as needed. For Australian QA, `grader` defaults to the evaluated model and `second_grader` to `openrouter/deepseek/deepseek-v4.1-flash-1017`. Override them with `--model-role grader=<model>` and `--model-role second_grader=<model>`. The [grading code](../src/legal_agent/evals/grading.py) awards 1 for correct, 0.5 for partially correct and 0 for incorrect. Self-grading can be biased. Deterministic citation tasks and Track C use programmatic scoring.

Shell tasks require Docker with Compose and a running daemon. The initial image build downloads packages. During evaluation, the [Compose files](../sandbox) disable container networking, mount research data read-only and set CPU, memory and process limits. Only run trusted images and configurations. The host process still contacts model providers.

## Track C · US citation checking

Start with the closed-book baseline. It only needs the LePhantomCite benchmark and model access. Scoring uses the labelled spans.

```bash
inspect eval src/legal_agent/evals/us_cite.py@us_cite_closed_book \
    --model "$MODEL" -M responses_api=true --limit 5 --log-dir logs/inspect
```

For the shell agent, build the Caselaw Access Project catalogue first. The original build wrote roughly 14 GB of Markdown across nearly a million files, plus the SQLite catalogue. Check the output for failed volumes and rerun the build to retry them.

```bash
python -m legal_agent.data.cap
inspect eval src/legal_agent/evals/us_cite.py@us_cite_agent -T pincite_span=true \
    --model "$MODEL" -M responses_api=true --limit 5 --log-dir logs/inspect
```

- Use `-T split=train` for development. The default is `test`.
- After the CAP build, optionally run `python -m legal_agent.data.courtlistener` and add `-T courtlistener=true` to the agent command. This sends missing citations to CourtListener and stores the responses locally.
- The default scoring rule is `-T typos=labelled`. See the [US results](results/us-citations.md) for the `optional` and `errors` variants. To rescore existing runs, substitute your log paths in `python scripts/rescore_us_cite.py --typos optional v1=logs/inspect/A.eval v2=logs/inspect/B.eval`.
- For an independent repeat, `-T replicate=1` selects a new cache key. Increase it for subsequent repeats.

## Retrieval without a model

Try `python examples/search.py` for an offline search example. To measure retrieval on [Legal RAG Bench](results/legal-rag-bench.md), run the following commands.

```bash
python scripts/eval_retrieval.py
python -m legal_agent.tools.search_cli --index indexes/legal_rag_bench.sqlite -k 3 honest reasonable mistake
```

The first command downloads the questions and passages, builds the SQLite FTS5 index and compares three BM25 settings. Look for recall at ten in the table and in `logs/retrieval/legal_rag_bench_bm25.json`. The second command prints ranked passages with paths relative to the sandbox corpus. File export happens separately when a shell task runs.

To expose the same search and read tools to a local MCP client, launch `python -m legal_agent.tools.server --corpus legal-rag-bench` using the virtual environment's Python. The server uses standard input and output and waits for a client.

## Track A · Victorian criminal law

Run five questions with one BM25 search per question.

```bash
inspect eval src/legal_agent/evals/legal_rag_bench.py@lrb_bm25_rag -T k=10 \
    --model "$MODEL" -M responses_api=true --limit 5 --log-dir logs/inspect
```

Change the task after `@` to compare approaches. Use `-T k=10` only for BM25 RAG. Omit `--limit 5` to run all 100 questions.

| ID | Task | Research tools |
| --- | --- | --- |
| B0 | `lrb_closed_book` | None |
| B1 | `lrb_bm25_rag` | Top *k* passages added once |
| A2 | `lrb_agent_search` | MCP `search` and `read` |
| A2-F | `lrb_agent_search_final` | Same tools plus a final answer call if the message budget runs out |
| A1 | `lrb_agent_bash` | Docker shell over exported Markdown |
| A3 | `lrb_agent_bash_search` | Docker shell plus BM25 `search` |

On [Legal RAG Bench](results/legal-rag-bench.md), one search retrieved the labelled passage in the top ten for 47 of 100 questions. The agent read it for 95.

## Track B · Australian corpus

Even the closed-book tasks need source data to prepare the questions. The original run used a 9.4 GB download, about 1.1 GB of exported documents and a 2 GB search index, plus temporary space and catalogues. The initial build can take tens of minutes.

```bash
inspect eval src/legal_agent/evals/oalc.py@oalc_agent_bash_search -T n=100 \
    --model "$MODEL" -M responses_api=true --limit 5 --log-dir logs/inspect
inspect eval src/legal_agent/evals/oalc.py@oalc_cite_bm25_rag -T kind=section \
    --model "$MODEL" -M responses_api=true --limit 5 --log-dir logs/inspect
```

| Task family | Closed book | BM25 RAG | Shell and search |
| --- | --- | --- | --- |
| Development QA | `oalc_closed_book` | `oalc_bm25_rag` | `oalc_agent_bash_search` |
| Exact answers | `oalc_cite_closed_book` | `oalc_cite_bm25_rag` | `oalc_cite_agent_bash_search` |

For QA, `-T n=100` selects a fixed development sample. For exact answers, `n` is per kind. Choose `resolve`, `section` or `citing` with `-T kind=...`, or omit the filter to include all three.

In the [Australian corpus experiments](results/australian-corpus.md), a single search often worked as well as the agent when questions reused a document’s wording.

## Inspect and compare runs

```bash
inspect view --log-dir logs/inspect
```

The viewer runs until stopped. In another shell with the same environment, compare completed runs using the appropriate sample threshold.

```bash
python scripts/compare_runs.py --task-prefix lrb --min-samples 5
python scripts/compare_runs.py --task-prefix oalc --by stratum
```

The comparison script selects the latest successful run per task with at least 100 samples by default. For paired QA runs on the same questions, append `--pair TASK_A TASK_B`. Its price assumptions are historical and specific to Muse. Cached responses may reduce reported usage. Keep logs private.
