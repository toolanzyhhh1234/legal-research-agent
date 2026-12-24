"""Track B: the Open Australian Legal Corpus (subset oalc-s1).

Development tasks on Open Australian Legal QA questions whose source
documents are in the subset (see legal_agent.data.oalqa):

    inspect eval src/legal_agent/evals/oalc.py@oalc_closed_book
    inspect eval src/legal_agent/evals/oalc.py@oalc_bm25_rag
    inspect eval src/legal_agent/evals/oalc.py@oalc_agent_bash_search

Each runs a fixed sample of n questions (default 100: 50 on decisions, 50 on
legislation). Per-stratum results: scripts/compare_runs.py --by stratum.

Deterministic tasks (see legal_agent.data.oalc_tasks), scored by exact match with
no LLM judge:

    inspect eval src/legal_agent/evals/oalc.py@oalc_cite_closed_book
    inspect eval src/legal_agent/evals/oalc.py@oalc_cite_bm25_rag
    inspect eval src/legal_agent/evals/oalc.py@oalc_cite_agent_bash_search

Per-kind results: scripts/compare_runs.py --by kind.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import CachePolicy, ChatMessageUser, GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver, system_message

from legal_agent.data.oalc_subset import ChunkHit, SubsetIndex, export_subset, index_path
from legal_agent.data.oalc_tasks import score_answer, task_rows
from legal_agent.data.oalqa import load_dev_questions
from legal_agent.evals.agent import (
    CONTINUE_MESSAGE,
    SUBMIT_PROMPT,
    bash_trace,
    with_final_answer,
)
from legal_agent.evals.grading import answer_scorers, default_model_roles
from legal_agent.tools.shell import MAX_OUTPUT_CHARS, bash

SUBSET = "oalc-s1"
CACHE = CachePolicy(expiry=None)
AGENT_MESSAGE_LIMIT = 50  # as Track A
METRIC_DEPTH = 20
SANDBOX_COMPOSE = Path(__file__).resolve().parents[3] / "sandbox" / "compose-oalc.yaml"

SYSTEM_PROMPT = """\
You are a legal research assistant. Answer questions about Australian law: \
Commonwealth, state and territory legislation, and the decisions of Australian courts \
and tribunals.

Give a direct answer first, then explain the legal basis briefly, naming the \
legislation or decision it comes from. If the law is uncertain or depends on facts not \
given, say so."""

OALC_DESCRIPTION = (
    "part of the Open Australian Legal Corpus (as at March 2025): every in-force Act of the "
    "Commonwealth, New South Wales, Queensland, Western Australia, South Australia and "
    "Tasmania; decisions of the High Court, NSW Court of Appeal, NSW Court of Criminal "
    "Appeal and Full Federal Court from 2020 to 2025; and about 2,000 other decisions and "
    "legislative instruments"
)


def dev_questions(n: int):
    """Dev sample with the gold chunk's text attached for trajectory metrics."""
    dataset = load_dev_questions(n=n, name=SUBSET)
    conn = sqlite3.connect(index_path(SUBSET))
    for s in dataset:
        gold = s.metadata["gold_chunks"]
        row = (
            conn.execute("SELECT text FROM chunks_fts WHERE rowid = ?", (gold[0],)).fetchone()
            if gold
            else None
        )
        s.metadata["gold_text"] = row[0] if row else ""
    return dataset


# --- B0 and B1 -----------------------------------------------------------------


RETRY_MESSAGE = "Please answer the question above."


@solver
def generate_retry_filtered() -> Solver:
    """Generate; if Muse's content filter stops the answer, ask once more.

    The filter seems to judge only the latest user message: repeating the
    prompt is refused again, but a follow-up turn after the refused one is
    answered (10 of 10 refused dev questions). The agents recover the same way,
    because the react loop asks them to continue. Records
    metadata["content_filter"]: "none", "recovered" (the follow-up was
    answered) or "filtered" (both were stopped).
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state = await generate(state, cache=CACHE)
        outcome = "none"
        if state.output.stop_reason == "content_filter":
            state.messages.append(ChatMessageUser(content=RETRY_MESSAGE))
            state = await generate(state, cache=CACHE)
            filtered = state.output.stop_reason == "content_filter"
            outcome = "filtered" if filtered else "recovered"
        state.metadata["content_filter"] = outcome
        return state

    return solve


@task
def oalc_closed_book(n: int = 100) -> Task:
    """B0: no retrieval."""
    return Task(
        dataset=dev_questions(n),
        solver=[system_message(SYSTEM_PROMPT), generate_retry_filtered()],
        scorer=[*answer_scorers()],
        model_roles=default_model_roles(),
        metadata={"track": "B", "config": "B0", "subset": SUBSET},
    )


RAG_INSTRUCTIONS = """\
Answer the question using the passages below, retrieved from a corpus of Australian \
legislation and court decisions. They may or may not contain the answer. Rely on them \
where they are relevant and cite the document (and paragraph or section) you rely on. If \
the passages do not answer the question, say so, then give your best answer and make \
clear it is not based on the passages."""


def format_chunks(hits: list[ChunkHit]) -> str:
    out = []
    for h in hits:
        paras = (
            f' paragraphs="[{h.first_para}]-[{h.last_para}]"' if h.first_para is not None else ""
        )
        out.append(f'<passage document="{h.citation}"{paras}>\n{h.text.strip()}\n</passage>')
    return "\n\n".join(out)


@solver
def retrieve_chunks(index: SubsetIndex, k: int) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        question = state.input_text
        # The deterministic tasks search on the question without the answer format.
        hits = index.search(state.metadata.get("query", question), k=max(k, METRIC_DEPTH))
        state.metadata["retrieved_chunks"] = [h.chunk_id for h in hits]
        state.metadata["retrieved_docs"] = [h.version_id for h in hits]
        state.user_prompt.text = (
            f"{RAG_INSTRUCTIONS}\n\n{format_chunks(hits[:k])}\n\nQuestion: {question}"
        )
        return state

    return solve


@scorer(metrics={"*": [mean()]})
def chunk_retrieval(ks: tuple[int, ...] = (1, 5, 10, 20)) -> Scorer:
    """Gold document and gold chunk hit rates at k."""

    async def score(state: TaskState, target: Target) -> Score:
        docs = state.metadata.get("retrieved_docs", [])
        chunks = state.metadata.get("retrieved_chunks", [])
        gold_doc, gold_chunks = state.metadata["version_id"], set(state.metadata["gold_chunks"])
        value = {}
        for k in ks:
            value[f"doc@{k}"] = float(gold_doc in docs[:k])
            value[f"chunk@{k}"] = float(bool(gold_chunks & set(chunks[:k])))
        return Score(value=value)

    return score


@task
def oalc_bm25_rag(n: int = 100, k: int = 10) -> Task:
    """B1: the top-k BM25 chunks in the prompt."""
    export_subset(SUBSET)
    index = SubsetIndex(SUBSET)
    return Task(
        dataset=dev_questions(n),
        solver=[
            system_message(SYSTEM_PROMPT),
            retrieve_chunks(index, k),
            generate_retry_filtered(),
        ],
        scorer=[*answer_scorers(), chunk_retrieval()],
        model_roles=default_model_roles(),
        metadata={"track": "B", "config": "B1", "subset": SUBSET, "k": k},
    )


# --- A3: bash + search --------------------------------------------------------------

OALC_BASH_INSTRUCTIONS = """\
You have a bash shell in a sandbox containing {corpus_description}. Each document is a \
Markdown file under /corpus (read-only):

- Legislation: /corpus/<jurisdiction>/legislation/acts/<title>.md, and legislative \
instruments under legislation/instruments; jurisdiction is cth, nsw, qld, wa, sa or tas. \
For example /corpus/nsw/legislation/acts/civil-liability-act-2002.md.
- Decisions: /corpus/<jurisdiction>/decisions/<COURT>/<year>/<year>-<court>-<number>.md, \
e.g. /corpus/nsw/decisions/NSWCA/2021/2021-nswca-161.md for [2021] NSWCA 161.

Each file starts with a header giving the document's citation, ID, type, jurisdiction, \
date and URL. In decisions, numbered paragraphs start with [n]. /corpus/INDEX.tsv lists \
every file with its citation, type and date. rg (ripgrep), grep, find, sed, awk, head \
and wc are available; there is no network.

There is also a search command for ranked keyword (BM25) search over passages of all \
documents: search [-k N] [--in FOLDER] words... prints, for each matching passage, its \
file, the paragraphs or line where it starts, the document's citation and an excerpt \
(10 results by default, at most 20). --in limits the search to a folder, e.g. \
--in nsw/legislation/acts or --in cth/decisions/FCAFC.

Use the shell to research the question before answering:

- Search with several different phrasings, and include the legal terms the legislation \
or courts would use. Use rg for exact phrases, names, citations and section numbers.
- Documents can be long (some Acts run to millions of characters), so do not cat whole \
files: find the relevant part with search or rg -n, then print it with sed -n, e.g. \
sed -n '120,180p' FILE.
- Read the relevant provisions or paragraphs before relying on them.
- Command output is capped at about {max_chars:,} characters, so narrow broad searches.
- Base your answer on what the documents say, and cite them precisely: the Act and \
section, or the decision's citation and paragraph, e.g. Civil Liability Act 2002 (NSW) \
s 5B, or Nguyen v Nguyen [2021] NSWCA 161 at [12].
- If the documents do not settle the question, say so and give your best answer, making \
clear which parts are not supported by them."""


def oalc_bash_agent():
    from inspect_ai.agent import AgentPrompt, AgentSubmit, react

    return react(
        prompt=AgentPrompt(
            instructions=SYSTEM_PROMPT
            + "\n\n"
            + OALC_BASH_INSTRUCTIONS.format(
                corpus_description=OALC_DESCRIPTION, max_chars=MAX_OUTPUT_CHARS
            ),
            handoff_prompt=None,
            assistant_prompt=None,
            submit_prompt=SUBMIT_PROMPT,
        ),
        tools=[bash()],
        submit=AgentSubmit(
            description="Submit your final answer to the user.",
            answer_only=True,
            keep_in_messages=True,
        ),
        on_continue=CONTINUE_MESSAGE.replace("the tools", "the shell"),
    )


@task
def oalc_agent_bash_search(n: int = 100, message_limit: int = AGENT_MESSAGE_LIMIT) -> Task:
    """A3 on Track B: bash + search over the subset's files, forced final answer."""
    export_subset(SUBSET)
    return Task(
        dataset=dev_questions(n),
        solver=with_final_answer(oalc_bash_agent(), max_messages=message_limit, cache=CACHE),
        scorer=[*answer_scorers(), bash_trace(gold_key="path", gold_text_key="gold_text")],
        model_roles=default_model_roles(),
        sandbox=("docker", str(SANDBOX_COMPOSE)),
        config=GenerateConfig(cache=CACHE, max_tool_output=64 * 1024),
        message_limit=message_limit + 10,
        metadata={"track": "B", "config": "A3", "subset": SUBSET},
    )


# --- deterministic tasks ------------------------------------------------------------


def citation_tasks(kind: str | None = None, n: int | None = None) -> MemoryDataset:
    """The deterministic tasks; kind = resolve, section or citing (default all);
    n = the first n of each kind."""
    counts: dict[str, int] = {}
    samples = []
    for r in task_rows(SUBSET):
        if kind and r["kind"] != kind:
            continue
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        if n is not None and counts[r["kind"]] > n:
            continue
        samples.append(
            Sample(
                id=r["id"],
                input=f"{r['question']}\n\n{r['format']}",
                target=r["gold"],
                metadata={"kind": r["kind"], "query": r["question"], "gold": r["gold"]},
            )
        )
    return MemoryDataset(samples=samples, name=f"tasks-{SUBSET}")


@scorer(metrics={"*": [mean()]})
def exact_answer() -> Scorer:
    """Exact match of the ANSWER line against the gold (a set, for citing)."""

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        value = score_answer(state.metadata["kind"], completion, state.metadata["gold"])
        return Score(value=value, answer=completion.strip().split("\n")[-1][:300])

    return score


def _cite_task(solver, config_name: str, kind: str | None, n: int | None, **kw) -> Task:
    return Task(
        dataset=citation_tasks(kind, n),
        solver=solver,
        scorer=kw.pop("scorer", [exact_answer()]),
        metadata={"track": "B", "config": config_name, "subset": SUBSET, "tasks": "deterministic"},
        **kw,
    )


@task
def oalc_cite_closed_book(kind: str | None = None, n: int | None = None) -> Task:
    """B0 on the deterministic tasks."""
    return _cite_task([system_message(SYSTEM_PROMPT), generate_retry_filtered()], "B0", kind, n)


@task
def oalc_cite_bm25_rag(kind: str | None = None, n: int | None = None, k: int = 10) -> Task:
    """B1 on the deterministic tasks: top-k BM25 chunks for the question."""
    export_subset(SUBSET)
    index = SubsetIndex(SUBSET)
    solver = [system_message(SYSTEM_PROMPT), retrieve_chunks(index, k), generate_retry_filtered()]
    return _cite_task(solver, "B1", kind, n)


@task
def oalc_cite_agent_bash_search(
    kind: str | None = None, n: int | None = None, message_limit: int = AGENT_MESSAGE_LIMIT
) -> Task:
    """A3 on the deterministic tasks."""
    export_subset(SUBSET)
    return _cite_task(
        with_final_answer(oalc_bash_agent(), max_messages=message_limit, cache=CACHE),
        "A3",
        kind,
        n,
        scorer=[exact_answer(), bash_trace(gold_key="no_gold")],
        sandbox=("docker", str(SANDBOX_COMPOSE)),
        config=GenerateConfig(cache=CACHE, max_tool_output=64 * 1024),
        message_limit=message_limit + 10,
    )
