"""Single-pass RAG solver and retrieval scorer, shared across tracks."""

from __future__ import annotations

from collections.abc import Callable

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from legal_agent.retrieval.bm25 import Hit
from legal_agent.retrieval.metrics import first_relevant_rank

# Retrieve this many passages for retrieval metrics, even if fewer go into
# the prompt.
METRIC_DEPTH = 20

RAG_INSTRUCTIONS = """\
Answer the question using the passages below, retrieved from a legal research \
corpus. They may or may not contain the answer. Rely on them where they are relevant and \
cite them by passage ID in square brackets, e.g. [1.2-c2-s2]. If the passages do not \
answer the question, say so, then give your best answer and make clear it is not based \
on the passages."""


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f'<passage id="{h.id}" title="{h.title}">\n{h.text}\n</passage>' for h in hits
    )


@solver
def retrieve_into_prompt(search: Callable[[str, int], list[Hit]], k: int) -> Solver:
    """Retrieve passages for the question and prepend them to the user prompt.

    Records the ranked IDs (to METRIC_DEPTH) in state.metadata["retrieved_ids"].
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        question = state.input_text
        hits = search(question, max(k, METRIC_DEPTH))
        state.metadata["retrieved_ids"] = [h.id for h in hits]
        state.metadata["context_ids"] = [h.id for h in hits[:k]]
        state.user_prompt.text = (
            f"{RAG_INSTRUCTIONS}\n\n{format_passages(hits[:k])}\n\nQuestion: {question}"
        )
        return state

    return solve


@scorer(metrics={"*": [mean()]})
def retrieval_hits(ks: tuple[int, ...] = (1, 5, 10, 20)) -> Scorer:
    """Hit rate at each k and reciprocal rank of the labelled passage."""

    async def score(state: TaskState, target: Target) -> Score:
        ranked = state.metadata.get("retrieved_ids", [])
        relevant = {state.metadata["relevant_passage_id"]}
        rank = first_relevant_rank(ranked, relevant)
        value = {f"hit@{k}": float(rank is not None and rank <= k) for k in ks}
        value["rr"] = 1.0 / rank if rank else 0.0
        in_context = bool(relevant & set(state.metadata.get("context_ids", [])))
        return Score(value=value, answer=str(rank), explanation=f"gold in context: {in_context}")

    return score
