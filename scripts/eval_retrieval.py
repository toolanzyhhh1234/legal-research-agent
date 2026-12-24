"""Retrieval-only evaluation on Legal RAG Bench (no model calls, free).

Ranks the 4,876 passages for each of the 100 questions and reports how often
the labelled passage is found. Also compares a few BM25 variants.

Usage:
    .venv/bin/python scripts/eval_retrieval.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from legal_agent.data.legal_rag_bench import get_bm25_index, load_passages, load_questions
from legal_agent.retrieval import bm25
from legal_agent.retrieval.bm25 import BM25Index
from legal_agent.retrieval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

KS = (1, 3, 5, 10, 20, 50)
OUT = Path("logs/retrieval/legal_rag_bench_bm25.json")


def evaluate(index: BM25Index) -> dict[str, float]:
    questions = list(load_questions())
    totals: dict[str, float] = {}
    for s in questions:
        ranked = [h.id for h in index.search(s.input, k=max(KS))]
        relevant = {s.metadata["relevant_passage_id"]}
        row = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in KS}
        row["mrr@50"] = reciprocal_rank(ranked, relevant, 50)
        row["ndcg@10"] = ndcg_at_k(ranked, relevant, 10)
        for key, val in row.items():
            totals[key] = totals.get(key, 0.0) + val
    return {key: val / len(questions) for key, val in totals.items()}


def main() -> None:
    results: dict[str, dict[str, float]] = {}
    results["porter, title x2 (default)"] = evaluate(get_bm25_index())

    passages = [(p.id, p.title, p.text) for p in load_passages().values()]
    with tempfile.TemporaryDirectory() as tmp:
        plain = BM25Index.build(Path(tmp) / "plain.sqlite", passages, tokenizer="unicode61")
        results["no stemming, title x2"] = evaluate(plain)
        bm25.TITLE_WEIGHT = 1.0
        results["porter, title x1"] = evaluate(get_bm25_index())
        bm25.TITLE_WEIGHT = 2.0

    keys = list(next(iter(results.values())))
    print(f"{'variant':30s} " + " ".join(f"{k:>10s}" for k in keys))
    for name, r in results.items():
        print(f"{name:30s} " + " ".join(f"{r[k]:10.3f}" for k in keys))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
