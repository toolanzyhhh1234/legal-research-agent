# Contributing to Legal Research Agent

This is a personal research project. A useful bug report includes the command, Python version, operating system, expected result and a small fictional input that reproduces the problem. Omit credentials, private material, downloaded corpora and raw transcripts.

## Local checks

Follow the [installation steps](docs/evaluations.md#installation) and activate the virtual environment. Run these checks from the repository root.

```bash
python -m pip check
ruff check .
ruff format --check .
python examples/cite.py
python examples/search.py
python -m pytest -q
```

The default tests use small fixtures and temporary indexes. They require no provider keys, external data or Docker. To check the real Legal RAG Bench download and passage IDs separately, run `python -m pytest -q -m integration`. To validate the container definitions without starting containers, run the following with Docker Compose installed.

```bash
for file in sandbox/compose*.yaml; do
    docker compose -f "$file" config --quiet || exit 1
done
```

## Project layout

| Directory | Contents |
| --- | --- |
| [Data](src/legal_agent/data) | Benchmark loaders, document parsing and citation catalogues |
| [Tools](src/legal_agent/tools) | US citation lookup, MCP search and reading, sandboxed shell |
| [Evaluations](src/legal_agent/evals) | Inspect AI tasks, agent budgets and scoring |
| [Retrieval](src/legal_agent/retrieval) | SQLite FTS5, BM25 ranking and retrieval metrics |
| [Scripts](scripts) | Model checks, run comparisons and offline rescoring |

## Proposing changes

- Add a regression test for a fix. Prefer a small synthetic corpus so the default suite stays offline.
- Keep tool code used inside Docker compatible with the [sandbox image](sandbox/Dockerfile). The image mounts the source tree and has no project virtual environment.
- Describe changes to prompts, budgets, retrieval or scoring explicitly. For new results, report the dataset revision, split, sample size, model, judge, settings and cache use. Distinguish development runs from held-out results.
- Keep dependency changes in `pyproject.toml` and update `requirements.lock` from a clean environment. Verify the constrained editable install before submitting.

The [evaluation guide](docs/evaluations.md) lists the commands for each track.
