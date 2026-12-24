"""Track A: Legal RAG Bench tasks.

Implemented: B0 (closed book), B1 (single-pass BM25 RAG), A2 (agent with
search and read tools) and A2-F (A2 with a forced final answer when the
budget runs out). Every configuration uses the same dataset, system
prompt and answer scorers so results are directly comparable.

Run (see docs/evaluations.md for the model setup):

    inspect eval src/legal_agent/evals/legal_rag_bench.py@lrb_closed_book \\
        --model openai-api/meta-ai/muse-ember-1.1 -M responses_api=true
"""

from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.model import CachePolicy, GenerateConfig
from inspect_ai.solver import generate, system_message

from legal_agent.data.legal_rag_bench import (
    export_passage_files,
    get_bm25_index,
    load_passages,
    load_questions,
)
from legal_agent.evals.agent import (
    agent_trace,
    bash_research_agent,
    bash_trace,
    research_agent,
    with_final_answer,
)
from legal_agent.evals.grading import answer_scorers, default_model_roles
from legal_agent.evals.rag import retrieval_hits, retrieve_into_prompt
from legal_agent.tools.server import LEGAL_RAG_BENCH_DESCRIPTION

# Shared by every Track A configuration. The questions are about Victorian
# criminal law; stating that here keeps the closed-book baseline fair, since
# retrieval configurations get the jurisdiction implicitly from the corpus.
SYSTEM_PROMPT = """\
You are a legal research assistant. Answer questions about Victorian criminal law and \
procedure, including the directions judges give to juries in criminal trials.

Give a direct answer first (for example "Yes", "No", or the rule that applies), then \
explain the legal basis briefly. If the law is uncertain or depends on facts not given, \
say so."""

# Cache model responses indefinitely so reruns of identical requests are free.
CACHE = CachePolicy(expiry=None)


@task
def lrb_closed_book(limit: int | None = None) -> Task:
    """B0: the model answers from its own knowledge, with no retrieval."""
    return Task(
        dataset=load_questions(limit=limit),
        solver=[system_message(SYSTEM_PROMPT), generate(cache=CACHE)],
        scorer=answer_scorers(),
        model_roles=default_model_roles(),
        metadata={"track": "A", "config": "B0"},
    )


@task
def lrb_bm25_rag(k: int = 10, limit: int | None = None) -> Task:
    """B1: retrieve the top-k BM25 passages once, then answer from them."""
    index = get_bm25_index()
    return Task(
        dataset=load_questions(limit=limit),
        solver=[
            system_message(SYSTEM_PROMPT),
            retrieve_into_prompt(index.search, k=k),
            generate(cache=CACHE),
        ],
        scorer=[*answer_scorers(), retrieval_hits()],
        model_roles=default_model_roles(),
        metadata={"track": "A", "config": "B1", "k": k},
    )


# Budget shared by all agent configurations (A1-A6) for matched comparisons.
AGENT_MESSAGE_LIMIT = 50  # ~24 tool calls


@task
def lrb_agent_search(limit: int | None = None, message_limit: int = AGENT_MESSAGE_LIMIT) -> Task:
    """A2: ReAct agent with the search and read tools (MCP server)."""
    return Task(
        dataset=load_questions(limit=limit),
        solver=research_agent(
            SYSTEM_PROMPT, corpus="legal-rag-bench", corpus_description=LEGAL_RAG_BENCH_DESCRIPTION
        ),
        scorer=[*answer_scorers(), agent_trace()],
        model_roles=default_model_roles(),
        config=GenerateConfig(cache=CACHE),
        message_limit=message_limit,
        metadata={"track": "A", "config": "A2"},
    )


@task
def lrb_agent_search_final(
    limit: int | None = None, message_limit: int = AGENT_MESSAGE_LIMIT
) -> Task:
    """A2-F: A2, plus one tool-free final-answer call if the budget runs out.

    Same agent, prompts and budget as A2, so with cached model calls the
    trajectories match A2's up to the budget; only the stopping policy differs.
    """
    agent = research_agent(
        SYSTEM_PROMPT, corpus="legal-rag-bench", corpus_description=LEGAL_RAG_BENCH_DESCRIPTION
    )
    return Task(
        dataset=load_questions(limit=limit),
        solver=with_final_answer(agent, max_messages=message_limit, cache=CACHE),
        scorer=[*answer_scorers(), agent_trace()],
        model_roles=default_model_roles(),
        config=GenerateConfig(cache=CACHE),
        # Safety net above the agent's own budget (the final call adds 2 messages).
        message_limit=message_limit + 10,
        metadata={"track": "A", "config": "A2-F"},
    )


SANDBOX_DIR = Path(__file__).resolve().parents[3] / "sandbox"
SANDBOX_COMPOSE = SANDBOX_DIR / "compose.yaml"
SANDBOX_SEARCH_COMPOSE = SANDBOX_DIR / "compose-search.yaml"


@task
def lrb_agent_bash(limit: int | None = None, message_limit: int = AGENT_MESSAGE_LIMIT) -> Task:
    """A1: ReAct agent with a bash shell over the passages as files in a Docker
    sandbox (read-only corpus, no network), with A2-F's budget and forced final
    answer, so A1 vs A2-F compares the tools only.
    """
    export_passage_files()
    agent = bash_research_agent(SYSTEM_PROMPT, corpus_description=LEGAL_RAG_BENCH_DESCRIPTION)
    return Task(
        dataset=load_questions(limit=limit),
        solver=with_final_answer(agent, max_messages=message_limit, cache=CACHE),
        scorer=[*answer_scorers(), bash_trace(lambda pid: load_passages()[pid].text)],
        model_roles=default_model_roles(),
        sandbox=("docker", str(SANDBOX_COMPOSE)),
        # The bash tool caps output itself; keep Inspect's byte limit above that cap.
        config=GenerateConfig(cache=CACHE, max_tool_output=64 * 1024),
        message_limit=message_limit + 10,
        metadata={"track": "A", "config": "A1"},
    )


@task
def lrb_agent_bash_search(
    limit: int | None = None, message_limit: int = AGENT_MESSAGE_LIMIT
) -> Task:
    """A3: A1 plus a `search` command (the same BM25 search as A2's tool) in the
    sandbox. Same budget and forced final answer as A1 and A2-F.
    """
    export_passage_files()
    get_bm25_index()  # mounted read-only into the sandbox
    agent = bash_research_agent(
        SYSTEM_PROMPT, corpus_description=LEGAL_RAG_BENCH_DESCRIPTION, search_command=True
    )
    return Task(
        dataset=load_questions(limit=limit),
        solver=with_final_answer(agent, max_messages=message_limit, cache=CACHE),
        scorer=[*answer_scorers(), bash_trace(lambda pid: load_passages()[pid].text)],
        model_roles=default_model_roles(),
        sandbox=("docker", str(SANDBOX_SEARCH_COMPOSE)),
        config=GenerateConfig(cache=CACHE, max_tool_output=64 * 1024),
        message_limit=message_limit + 10,
        metadata={"track": "A", "config": "A3"},
    )
