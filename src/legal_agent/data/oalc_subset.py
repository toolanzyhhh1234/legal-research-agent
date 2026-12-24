"""OALC subsets: selection, Markdown export and the search index.

A subset is exported once to

- data/corpus/<name>/: one Markdown file per document, laid out so that ls,
  globs and rg are meaningful (see doc_path), plus INDEX.tsv listing every
  file with its citation, type and date; and
- indexes/<name>.sqlite: document metadata, numbered paragraphs (offsets into
  the Markdown files) and an FTS5 index of paragraph-aware chunks.

Subset s1 (Track B development): every in-force Act (all jurisdictions, no
bills), appellate decisions from 2020 (HCA, NSWCA, NSWCCA, FCAFC), and the
source documents of the Open Australian Legal QA questions.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from legal_agent.data.oalc import MNC, ROOT, Catalog, Document
from legal_agent.data.oalc_parse import CHUNK_CHARS, Paragraph, chunk, render_body
from legal_agent.retrieval.bm25 import TEXT_WEIGHT, TITLE_WEIGHT, to_fts_query

JURISDICTIONS = {
    "commonwealth": ("cth", "Commonwealth"),
    "new_south_wales": ("nsw", "New South Wales"),
    "queensland": ("qld", "Queensland"),
    "western_australia": ("wa", "Western Australia"),
    "south_australia": ("sa", "South Australia"),
    "tasmania": ("tas", "Tasmania"),
    "norfolk_island": ("nf", "Norfolk Island"),
}
SOURCES = {
    "federal_register_of_legislation": "Federal Register of Legislation",
    "federal_court_of_australia": "Federal Court of Australia",
    "high_court_of_australia": "High Court of Australia",
    "nsw_caselaw": "NSW Caselaw",
    "nsw_legislation": "NSW Legislation",
    "queensland_legislation": "Queensland Legislation",
    "western_australian_legislation": "Western Australian Legislation",
    "south_australian_legislation": "South Australian Legislation",
    "tasmanian_legislation": "Tasmanian Legislation",
}
KIND_DIRS = {
    "primary_legislation": "legislation/acts",
    "secondary_legislation": "legislation/instruments",
    "bill": "legislation/bills",
}


def files_dir(name: str) -> Path:
    return ROOT / "data" / "corpus" / name


def index_path(name: str) -> Path:
    return ROOT / "indexes" / f"{name}.sqlite"


# --- selection -------------------------------------------------------------


@cache
def oalqa_rows() -> list[dict]:
    from huggingface_hub import hf_hub_download

    from legal_agent.data.oalc import QA_REPO_ID

    path = hf_hub_download(QA_REPO_ID, "qa.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def select_s1(catalog: Catalog) -> list[str]:
    acts = catalog.query("SELECT version_id FROM documents WHERE type = 'primary_legislation'")
    appellate = catalog.query(
        "SELECT version_id FROM documents WHERE court IN ('HCA','NSWCA','NSWCCA','FCAFC') "
        "AND year >= 2020"
    )
    ids = {r[0] for r in acts} | {r[0] for r in appellate}
    qa_ids = {r["source"]["version_id"] for r in oalqa_rows()}
    for i in range(0, len(qa_ids), 900):
        chunk_ids = sorted(qa_ids)[i : i + 900]
        rows = catalog.query(
            f"SELECT version_id FROM documents WHERE type != 'bill' AND version_id IN "
            f"({','.join('?' * len(chunk_ids))})",
            chunk_ids,
        )
        ids |= {r[0] for r in rows}
    return sorted(ids)


SUBSETS = {"oalc-s1": select_s1}


# --- layout and rendering ----------------------------------------------------


def slugify(text: str, max_len: int = 90) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "untitled"


def doc_path(doc: Document) -> str:
    """Relative path of a document's Markdown file, e.g.
    nsw/legislation/acts/civil-liability-act-2002.md or
    nsw/decisions/NSWCA/2021/2021-nswca-161.md."""
    jur = JURISDICTIONS.get(doc.jurisdiction, (doc.jurisdiction, doc.jurisdiction))[0]
    if doc.type == "decision":
        mnc = MNC.findall(doc.citation)
        court = mnc[-1][1] if mnc else doc.source
        year = (mnc[-1][0] if mnc else (doc.date or "")[:4]) or "undated"
        name = f"{mnc[-1][0]}-{mnc[-1][1]}-{mnc[-1][2]}".lower() if mnc else slugify(doc.citation)
        return f"{jur}/decisions/{court}/{year}/{name}.md"
    title = re.sub(r"\s*\((Cth|NSW|Qld|WA|SA|Tas|NI|NT|ACT)\)\s*$", "", doc.citation)
    return f"{jur}/{KIND_DIRS.get(doc.type, doc.type)}/{slugify(title)}.md"


def render_header(doc: Document, paras: list[Paragraph]) -> str:
    jur = JURISDICTIONS.get(doc.jurisdiction, ("", doc.jurisdiction))[1]
    lines = [
        f"# {doc.citation}",
        "",
        f"ID: {doc.version_id}",
        f"Type: {doc.type.replace('_', ' ')} | Jurisdiction: {jur} | "
        f"Source: {SOURCES.get(doc.source, doc.source)}",
        f"Date: {doc.date or 'unknown'} | URL: {doc.url}",
    ]
    numbered = [p.number for p in paras if p.number is not None]
    if numbered:
        lines.append(f"Paragraphs: [{numbered[0]}] to [{numbered[-1]}], marked [n] in the text")
    if doc.mime == "application/pdf":
        lines.append("Note: text extracted from a PDF by OCR; it may contain recognition errors")
    return "\n".join(lines) + "\n\n---\n\n"


@dataclass(frozen=True)
class Rendered:
    path: str
    markdown: str
    paras: list[Paragraph]  # offsets into markdown


def render(doc: Document, path: str) -> Rendered:
    body, paras = render_body(doc.text.strip("\n"), doc.source)
    header = render_header(doc, paras)
    shift = len(header)
    return Rendered(
        path,
        header + body + "\n",
        [Paragraph(p.number, p.start + shift, p.end + shift) for p in paras],
    )


# --- export and index --------------------------------------------------------

SCHEMA = """
CREATE TABLE docs (
    version_id TEXT PRIMARY KEY, path TEXT UNIQUE, citation TEXT, type TEXT,
    jurisdiction TEXT, source TEXT, court TEXT, date TEXT, url TEXT, mime TEXT,
    chars INTEGER
);
CREATE TABLE paragraphs (
    version_id TEXT, number INTEGER, start INTEGER, end INTEGER,
    PRIMARY KEY (version_id, number)
) WITHOUT ROWID;
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, version_id TEXT, idx INTEGER, start INTEGER, end INTEGER,
    line INTEGER, first_para INTEGER, last_para INTEGER
);
CREATE INDEX chunks_doc ON chunks (version_id, idx);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, text, tokenize='porter unicode61');
"""


def export_subset(name: str = "oalc-s1", catalog: Catalog | None = None, rebuild: bool = False):
    """Write the subset's Markdown files and build its index (both atomically)."""
    out_dir, db_path = files_dir(name), index_path(name)
    if out_dir.exists() and db_path.exists() and not rebuild:
        return out_dir, db_path
    catalog = catalog or Catalog()
    ids = SUBSETS[name](catalog)
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    tmp_db = db_path.with_suffix(".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_db.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(tmp_db)
    conn.executescript(SCHEMA)
    used: set[str] = set()
    index_lines = ["path\tcitation\ttype\tdate"]
    chunk_id = 0
    for n, doc in enumerate(catalog.read(ids), start=1):
        path = doc_path(doc)
        if path in used:  # same title in one folder: disambiguate by version ID
            stem = path.removesuffix(".md")
            path = f"{stem}-{hashlib.sha1(doc.version_id.encode()).hexdigest()[:6]}.md"
        used.add(path)
        r = render(doc, path)
        f = tmp_dir / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(r.markdown, encoding="utf-8")
        index_lines.append(f"{path}\t{doc.citation}\t{doc.type}\t{doc.date or ''}")
        conn.execute(
            "INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                doc.version_id, path, doc.citation, doc.type, doc.jurisdiction, doc.source,
                doc.court, doc.date, doc.url, doc.mime, len(r.markdown),
            ),
        )  # fmt: skip
        conn.executemany(
            "INSERT OR IGNORE INTO paragraphs VALUES (?,?,?,?)",
            [(doc.version_id, p.number, p.start, p.end) for p in r.paras if p.number is not None],
        )
        body_paras = r.paras or [Paragraph(None, 0, len(r.markdown))]
        line, pos = 1, 0
        for c in chunk(r.markdown, body_paras, CHUNK_CHARS):
            chunk_id += 1
            line += r.markdown.count("\n", pos, c.start)  # 1-based line of chunk start
            pos = c.start
            conn.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                (
                    chunk_id, doc.version_id, c.index, c.start, c.end, line,
                    c.first_para, c.last_para,
                ),
            )  # fmt: skip
            conn.execute(
                "INSERT INTO chunks_fts (rowid, title, text) VALUES (?,?,?)",
                (chunk_id, doc.citation, r.markdown[c.start : c.end]),
            )
        if n % 1000 == 0:
            conn.commit()
            print(f"{n}/{len(ids)} documents, {chunk_id} chunks", flush=True)
    (tmp_dir / "INDEX.tsv").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    conn.commit()
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    conn.commit()
    conn.close()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    tmp_db.replace(db_path)
    return out_dir, db_path


# --- search ------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: int
    version_id: str
    path: str
    citation: str
    line: int
    first_para: int | None
    last_para: int | None
    score: float
    snippet: str
    text: str


class SubsetIndex:
    """BM25 search over a subset's chunks, and reads from its Markdown files."""

    def __init__(
        self, name: str = "oalc-s1", read_only: bool = True, path: Path | None = None
    ) -> None:
        path = path or index_path(name)
        if read_only:
            uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(path, check_same_thread=False)
        self.files = files_dir(name)

    def search(
        self, query: str, k: int = 10, snippet_tokens: int = 40, path_prefix: str = ""
    ) -> list[ChunkHit]:
        """Top chunks by BM25; path_prefix restricts to files under a folder."""
        match = to_fts_query(query)
        if match is None:
            return []
        prefix = path_prefix.strip().lstrip("./").removeprefix("corpus/")
        prefix = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self.conn.execute(
            "SELECT c.id, c.version_id, d.path, d.citation, c.line, c.first_para, c.last_para, "
            "bm25(chunks_fts, ?, ?) AS score, "
            "snippet(chunks_fts, 1, '**', '**', '…', ?), chunks_fts.text "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN docs d ON d.version_id = c.version_id "
            "WHERE chunks_fts MATCH ? AND d.path LIKE ? ESCAPE '\\' ORDER BY score LIMIT ?",
            (TITLE_WEIGHT, TEXT_WEIGHT, snippet_tokens, match, prefix + "%", k),
        ).fetchall()
        return [ChunkHit(*r) for r in rows]

    def doc(self, version_id: str) -> sqlite3.Row | None:
        self.conn.row_factory = sqlite3.Row
        try:
            return self.conn.execute(
                "SELECT * FROM docs WHERE version_id = ?", (version_id,)
            ).fetchone()
        finally:
            self.conn.row_factory = None

    def __len__(self) -> int:
        return self.conn.execute("SELECT count(*) FROM docs").fetchone()[0]


def iter_ids(name: str) -> Iterable[str]:
    conn = sqlite3.connect(index_path(name))
    yield from (r[0] for r in conn.execute("SELECT version_id FROM docs"))
