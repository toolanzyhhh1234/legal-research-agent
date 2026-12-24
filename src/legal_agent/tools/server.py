"""MCP server exposing the research tools over one corpus (stdio transport).

python -m legal_agent.tools.server --corpus legal-rag-bench
"""

from __future__ import annotations

import argparse

from mcp.server import MCPServer

from legal_agent.tools.corpus import CORPORA, PassageCorpus

LEGAL_RAG_BENCH_DESCRIPTION = (
    "passages from the Victorian Criminal Charge Book, the Judicial College of "
    "Victoria's bench book of jury directions and criminal procedure"
)
DESCRIPTIONS = {"legal-rag-bench": LEGAL_RAG_BENCH_DESCRIPTION}


def build_server(corpus: PassageCorpus) -> MCPServer:
    about = DESCRIPTIONS.get(corpus.name, corpus.name)
    server = MCPServer("legal-research-agent", instructions=f"Research tools over {about}.")

    @server.tool()
    def search(query: str, k: int = 10) -> str:
        """Search the corpus with BM25 keyword ranking.

        Matches passages containing any of the query's words (stemmed), ranked by
        relevance. Passages often use different wording from a question, so try
        several phrasings, including likely legal terms.

        Args:
            query: Keywords or a natural-language query.
            k: Number of results to return (1-20, default 10).
        """
        return corpus.search(query, k)

    @server.tool()
    def read(passage_id: str) -> str:
        """Read the full text of a passage by its ID (e.g. 1.2-c2-s2), as shown in search results.

        Also shows the IDs of the previous and next passages, which often continue
        the same topic.

        Args:
            passage_id: Passage ID exactly as shown in search results.
        """
        return corpus.read(passage_id)

    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=sorted(CORPORA), default="legal-rag-bench")
    args = parser.parse_args()
    build_server(CORPORA[args.corpus]()).run()


if __name__ == "__main__":
    main()
