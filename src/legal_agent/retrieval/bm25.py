"""BM25 search over a passage collection with SQLite FTS5.

The index is a single SQLite file. Natural-language queries are turned into
an OR of their content words, which makes FTS5's bm25() ranking behave as
standard bag-of-words BM25 (FTS5's default query syntax would otherwise
require every term to match).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Column weights for bm25(): title matches count more than body matches.
TITLE_WEIGHT = 2.0
TEXT_WEIGHT = 1.0

# Common English function words. Dropping them keeps OR queries from matching
# almost every passage; legal content words are kept.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no nor
    not now of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where
    which while who whom why will with would you your yours yourself yourselves
    """.split()
)

_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class Hit:
    id: str
    title: str
    text: str
    score: float  # bm25() score: more negative = better match
    snippet: str = ""  # matched excerpt with **highlighted** terms (search_snippets only)


def query_terms(query: str) -> list[str]:
    """Lower-cased content words of a query, de-duplicated, in order."""
    seen: dict[str, None] = {}
    for word in _WORD.findall(query.lower()):
        if word not in STOPWORDS and len(word) > 1:
            seen.setdefault(word, None)
    return list(seen)


def to_fts_query(query: str) -> str | None:
    """FTS5 MATCH expression: each term quoted (no operator injection), OR-ed."""
    terms = query_terms(query)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


class BM25Index:
    def __init__(self, path: str | Path, read_only: bool = False) -> None:
        self.path = Path(path)
        # Read-only after build; tool servers may query from worker threads.
        # read_only opens the file immutable, e.g. from a read-only mount.
        if read_only:
            uri = f"{self.path.resolve().as_uri()}?mode=ro&immutable=1"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(self.path, check_same_thread=False)

    @classmethod
    def build(
        cls,
        path: str | Path,
        passages: Iterable[tuple[str, str, str]],
        tokenizer: str = "porter unicode61",
    ) -> BM25Index:
        """Create (or replace) an index from (id, title, text) tuples."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        conn = sqlite3.connect(tmp)
        conn.execute(
            "CREATE VIRTUAL TABLE passages USING fts5("
            f"id UNINDEXED, title, text, tokenize='{tokenizer}')"
        )
        conn.executemany("INSERT INTO passages (id, title, text) VALUES (?, ?, ?)", passages)
        conn.commit()
        conn.close()
        tmp.replace(path)
        return cls(path)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        match = to_fts_query(query)
        if match is None:
            return []
        rows = self.conn.execute(
            "SELECT id, title, text, bm25(passages, 0.0, ?, ?) AS score "
            "FROM passages WHERE passages MATCH ? ORDER BY score LIMIT ?",
            (TITLE_WEIGHT, TEXT_WEIGHT, match, k),
        ).fetchall()
        return [Hit(id=r[0], title=r[1], text=r[2], score=r[3]) for r in rows]

    def search_snippets(self, query: str, k: int = 10, tokens: int = 40) -> list[Hit]:
        """Like search(), plus a short excerpt of each passage around the matches."""
        match = to_fts_query(query)
        if match is None:
            return []
        rows = self.conn.execute(
            "SELECT id, title, text, bm25(passages, 0.0, ?, ?) AS score, "
            "snippet(passages, 2, '**', '**', '…', ?) "
            "FROM passages WHERE passages MATCH ? ORDER BY score LIMIT ?",
            (TITLE_WEIGHT, TEXT_WEIGHT, tokens, match, k),
        ).fetchall()
        return [Hit(id=r[0], title=r[1], text=r[2], score=r[3], snippet=r[4]) for r in rows]

    def __len__(self) -> int:
        return self.conn.execute("SELECT count(*) FROM passages").fetchone()[0]
