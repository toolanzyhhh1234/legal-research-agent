"""`search` command for the Bash sandbox (A3): BM25 search printing file paths.

Same index, query handling and snippets as the MCP search tool, but each hit is
shown as its file path under /corpus, so the agent can open it. Standard library
only: it runs inside the sandbox with the source tree mounted read-only.

    search [-k N] QUERY...                                  (Legal RAG Bench)
    search --corpus oalc-s1 [-k N] [--in FOLDER] QUERY...   (OALC subset)
"""

from __future__ import annotations

import argparse
import os
import sys

from legal_agent.retrieval.bm25 import BM25Index

MAX_RESULTS = 20
DEFAULT_INDEXES = {
    "legal-rag-bench": "/index/legal_rag_bench.sqlite",
    "oalc-s1": "/index/oalc-s1.sqlite",
}


def passage_path(passage_id: str) -> str:
    """Relative path of a passage file: <part>/<section>/<id>.md, e.g. 1/1.2/1.2-c2-s2.md."""
    section = passage_id.split("-")[0]
    return f"{section.split('.')[0]}/{section}/{passage_id}.md"


def format_hits(index: BM25Index, query: str, k: int = 10) -> str:
    k = max(1, min(k, MAX_RESULTS))
    hits = index.search_snippets(query, k=k)
    if not hits:
        return f"No passages match {query!r}. Try different or broader terms."
    lines = [f"Top {len(hits)} passages for {query!r} (cat a file to read it in full):"]
    for i, h in enumerate(hits, start=1):
        excerpt = " ".join(h.snippet.split())
        lines.append(f"{i}. {passage_path(h.id)}  {h.title}\n   {excerpt}")
    return "\n".join(lines)


def format_chunk_hits(index, query: str, k: int = 10, folder: str = "") -> str:
    """OALC results: file, where the excerpt starts (paragraphs or line), citation."""
    k = max(1, min(k, MAX_RESULTS))
    hits = index.search(query, k=k, path_prefix=folder)
    where = f" in {folder}" if folder else ""
    if not hits:
        return f"No passages{where} match {query!r}. Try different or broader terms."
    lines = [f"Top {len(hits)} passages{where} for {query!r}:"]
    for i, h in enumerate(hits, start=1):
        if h.first_para is not None:
            loc = f"[{h.first_para}]" + (f"-[{h.last_para}]" if h.last_para != h.first_para else "")
            loc = f"paras {loc}, line {h.line}"
        else:
            loc = f"line {h.line}"
        excerpt = " ".join(h.snippet.split())
        lines.append(f"{i}. {h.path} ({loc})\n   {h.citation}\n   {excerpt}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="search",
        description="Ranked keyword (BM25) search over the passages. Prints each matching "
        "file with its title and an excerpt, best match first.",
    )
    parser.add_argument("query", nargs="+", help="search words (quotes optional)")
    parser.add_argument(
        "-k", type=int, default=10, help=f"number of results (default 10, max {MAX_RESULTS})"
    )
    parser.add_argument(
        "--corpus",
        default=os.environ.get("LEGAL_AGENT_CORPUS", "legal-rag-bench"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--in",
        dest="folder",
        default="",
        help="only search files under this folder, e.g. nsw/legislation/acts (OALC only)",
    )
    parser.add_argument("--index", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    index_path = args.index or DEFAULT_INDEXES[args.corpus]
    query = " ".join(args.query)
    if args.corpus == "legal-rag-bench":
        print(format_hits(BM25Index(index_path, read_only=True), query, args.k))
    else:
        from pathlib import Path

        from legal_agent.data.oalc_subset import SubsetIndex

        index = SubsetIndex(args.corpus, read_only=True, path=Path(index_path))
        print(format_chunk_hits(index, query, args.k, args.folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
