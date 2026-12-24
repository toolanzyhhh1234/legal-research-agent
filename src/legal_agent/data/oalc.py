"""Open Australian Legal Corpus (OALC): catalog, random access and subsets.

The corpus is one 9.4 GB JSON-lines file. build_catalog() reads it once and
records each document's metadata with its byte offset and length, so any
document can be read later with a single seek, and subsets can be chosen with
SQL instead of re-reading the file.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "isaacus/open-australian-legal-corpus"
QA_REPO_ID = "isaacus/open-australian-legal-qa"
ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = ROOT / "indexes" / "oalc_catalog.sqlite"

# Medium-neutral citation at the end of a decision's title, e.g. "... [2019] NSWCA 123".
MNC = re.compile(r"\[(\d{4})\]\s+([A-Za-z][A-Za-z0-9]*)\s+(\d+)")


def corpus_path() -> Path:
    """Local path of corpus.jsonl, downloading it on first use (9.4 GB)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO_ID, "corpus.jsonl", repo_type="dataset"))


@dataclass(frozen=True)
class Document:
    version_id: str
    type: str
    jurisdiction: str
    source: str
    citation: str
    mime: str
    date: str | None
    url: str
    text: str

    @property
    def court(self) -> str | None:
        """Court or tribunal code from the medium-neutral citation (decisions only)."""
        return court_of(self.citation) if self.type == "decision" else None


def court_of(citation: str) -> str | None:
    matches = MNC.findall(citation or "")
    return matches[-1][1] if matches else None


CATALOG_SCHEMA = """
CREATE TABLE documents (
    version_id TEXT PRIMARY KEY,
    type TEXT, jurisdiction TEXT, source TEXT, citation TEXT, mime TEXT,
    date TEXT, year INTEGER, url TEXT, court TEXT,
    chars INTEGER, offset INTEGER, length INTEGER
);
"""


def build_catalog(path: Path = CATALOG_PATH, corpus: Path | None = None) -> Path:
    """Read corpus.jsonl once and write one catalog row per document."""
    corpus = corpus or corpus_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    conn.executescript(CATALOG_SCHEMA)
    rows = []
    with open(corpus, "rb") as f:
        offset = 0
        for line in f:
            d = json.loads(line)
            date = d.get("date")
            rows.append(
                (
                    d["version_id"], d["type"], d["jurisdiction"], d["source"],
                    d["citation"], d.get("mime"), date, int(date[:4]) if date else None,
                    d["url"], court_of(d["citation"]) if d["type"] == "decision" else None,
                    len(d["text"]), offset, len(line),
                )
            )  # fmt: skip
            offset += len(line)
            if len(rows) >= 10_000:
                conn.executemany(f"INSERT INTO documents VALUES ({','.join('?' * 13)})", rows)
                rows.clear()
    conn.executemany(f"INSERT INTO documents VALUES ({','.join('?' * 13)})", rows)
    conn.execute("CREATE INDEX documents_source ON documents (source, type)")
    conn.execute("CREATE INDEX documents_court ON documents (court)")
    conn.commit()
    conn.close()
    tmp.replace(path)
    return path


class Catalog:
    """Metadata queries over the catalog, and document reads from corpus.jsonl."""

    def __init__(self, path: Path = CATALOG_PATH, corpus: Path | None = None) -> None:
        if not path.exists():
            build_catalog(path, corpus)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._corpus = corpus

    @property
    def corpus(self) -> Path:
        if self._corpus is None:
            self._corpus = corpus_path()
        return self._corpus

    def query(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

    def read(self, version_ids: Iterable[str]) -> Iterator[Document]:
        """Documents in file order (sequential reads), whatever the input order."""
        ids = list(version_ids)
        rows = []
        for i in range(0, len(ids), 900):
            chunk = ids[i : i + 900]
            rows += self.query(
                f"SELECT offset, length FROM documents WHERE version_id IN "
                f"({','.join('?' * len(chunk))})",
                chunk,
            )
        with open(self.corpus, "rb") as f:
            for row in sorted(rows, key=lambda r: r["offset"]):
                f.seek(row["offset"])
                d = json.loads(f.read(row["length"]))
                yield Document(
                    **{k: d.get(k) for k in Document.__dataclass_fields__}  # type: ignore[arg-type]
                )

    def get(self, version_id: str) -> Document | None:
        return next(self.read([version_id]), None)
