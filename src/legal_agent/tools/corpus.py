"""Research tools over a passage corpus, independent of any agent framework.

Each tool returns plain text written for a model to read. The MCP server
(legal_agent.tools.server) exposes these to agents; the product backend and tests
can call them directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from legal_agent.retrieval.bm25 import BM25Index

MAX_SEARCH_RESULTS = 20


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str
    footnotes: str = ""


class PassageCorpus:
    """search() and read() over an ordered collection of passages."""

    def __init__(self, name: str, docs: list[Doc], index: BM25Index) -> None:
        self.name = name
        self.docs = {d.id: d for d in docs}
        self.order = [d.id for d in docs]
        self.position = {doc_id: i for i, doc_id in enumerate(self.order)}
        self.index = index

    def search(self, query: str, k: int = 10) -> str:
        """Ranked BM25 results: passage ID, title and an excerpt for each."""
        k = max(1, min(k, MAX_SEARCH_RESULTS))
        hits = self.index.search_snippets(query, k=k)
        if not hits:
            return f"No passages match {query!r}. Try different or broader terms."
        lines = [f"Top {len(hits)} passages for {query!r} (use read to see the full text):"]
        for i, h in enumerate(hits, start=1):
            excerpt = " ".join(h.snippet.split())
            lines.append(f"{i}. [{h.id}] {h.title}\n   {excerpt}")
        return "\n".join(lines)

    def read(self, passage_id: str) -> str:
        """Full text of one passage, with footnotes and its neighbours' IDs."""
        doc = self.docs.get(passage_id.strip().strip("[]"))
        if doc is None:
            raise ValueError(
                f"No passage with ID {passage_id!r}. Use IDs exactly as shown by search."
            )
        i = self.position[doc.id]
        prev_id = self.order[i - 1] if i > 0 else None
        next_id = self.order[i + 1] if i + 1 < len(self.order) else None
        parts = [f"[{doc.id}] {doc.title}", "", doc.text.strip()]
        if doc.footnotes.strip():
            parts += ["", "Footnotes:", doc.footnotes.strip()]
        parts += ["", f"Previous passage: {prev_id or 'none'} | Next passage: {next_id or 'none'}"]
        return "\n".join(parts)


def legal_rag_bench_corpus() -> PassageCorpus:
    from legal_agent.data.legal_rag_bench import get_bm25_index, load_passages

    docs = [Doc(p.id, p.title, p.text, p.footnotes) for p in load_passages().values()]
    return PassageCorpus("legal-rag-bench", docs, get_bm25_index())


CORPORA = {"legal-rag-bench": legal_rag_bench_corpus}
