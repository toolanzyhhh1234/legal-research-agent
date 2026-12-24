"""Track C corpus: US case law from the Caselaw Access Project (CAP), as Markdown.

CAP's static bulk export (https://static.case.law, CC0) has one zip per reporter
volume, holding each case as JSON (metadata) and HTML (text, with the reporter's
page breaks as `<a class="page-label" data-label="512">*512</a>`). Each case
becomes one Markdown file, us-cap/<reporter>/<volume>/<file_name>.md, with the
page breaks kept inline as [*512], so a pincite ("830 F.3d at 514") can be
checked with rg.

Coverage (v0): every volume of the Supreme Court and federal appellate
reporters (FULL_REPORTERS), plus any other volume cited in LePhantomCite
(volumes are picked from the citation strings the agent also sees, never
from the gold labels). Not covered: Westlaw and LEXIS citations, F.4th, and
volumes CAP has not published (e.g. F.3d after vol. 935, U.S. after 2014).
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from html.parser import HTMLParser
from pathlib import Path

from legal_agent.data.oalc import ROOT

BASE_URL = "https://static.case.law"
NAME = "us-cap"
FULL_REPORTERS = ("us", "s-ct", "l-ed", "l-ed-2d", "f", "f2d", "f3d")
USER_AGENT = "legal-research-agent/0.1 (benchmark corpus build)"


def files_dir() -> Path:
    return ROOT / "data" / "corpus" / NAME


def catalog_path() -> Path:
    return ROOT / "indexes" / f"{NAME}.sqlite"


def cite_key(cite: str) -> str | None:
    """Normalised "volume reporter page": "136 S.Ct. 1540" and "136 S. Ct. 1540"
    both give "136 sct 1540"."""
    m = re.match(r"\s*(\d{1,4})\s+(.+?)\s+(\d{1,5})\s*$", cite)
    if not m:
        return None
    return f"{int(m.group(1))} {reporter_key(m.group(2))} {int(m.group(3))}"


def reporter_key(reporter: str) -> str:
    return re.sub(r"[\s.]", "", reporter).lower()


# --- HTML to Markdown ------------------------------------------------------------------


class _CaseHTML(HTMLParser):
    """Collects lines of text: one per paragraph, page labels as [*n]."""

    BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.prefix = ""
        self.quote_depth = 0
        self.skip_depth = 0  # inside a page label or footnote mark (rendered by us)
        self.stack: list[str] = []

    def _flush(self) -> None:
        text = " ".join("".join(self.buf).split())
        if text:  # an empty flush keeps the prefix for the block's first text
            self.lines.append(self.prefix + text)
            self.prefix = ""
        self.buf = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "article" and "opinion" in cls:
            self._flush()
            kind = a.get("data-type", "opinion")
            self.lines.append("")
            self.lines.append(f"## Opinion ({kind})")
        elif tag == "section" and "head-matter" in cls:
            self._flush()
        elif tag == "aside" and "footnote" in cls:
            self._flush()
            self.prefix = f"[^{a.get('data-label', '?')}]: "
        elif tag == "blockquote":
            self._flush()
            self.quote_depth += 1
            self.prefix = "> " * self.quote_depth
        elif tag in self.BLOCKS:
            self._flush()
            if self.quote_depth and not self.prefix:
                self.prefix = "> " * self.quote_depth
        elif tag == "a" and "page-label" in cls:
            self.buf.append(f" [*{a.get('data-label', '?')}] ")
            self.skip_depth += 1
            self.stack.append("skip")
            return
        elif tag == "a" and "footnotemark" in cls:
            self.buf.append("[^")
            self.stack.append("fnmark")
            return
        elif tag == "br":
            self.buf.append(" ")
        if tag == "a":
            self.stack.append("a")

    def handle_endtag(self, tag):
        if tag == "a" and self.stack:
            kind = self.stack.pop()
            if kind == "skip":
                self.skip_depth -= 1
            elif kind == "fnmark":
                self.buf.append("]")
            return
        if tag == "blockquote":
            self._flush()
            self.quote_depth = max(0, self.quote_depth - 1)
            self.prefix = "> " * self.quote_depth
        elif tag in ("aside", "section", "article"):
            self._flush()
            self.prefix = ""
        elif tag in self.BLOCKS:
            self._flush()

    def handle_data(self, data):
        if not self.skip_depth:
            self.buf.append(data)

    def result(self) -> list[str]:
        self._flush()
        return self.lines


def html_lines(html: str) -> list[str]:
    parser = _CaseHTML()
    parser.feed(html)
    parser.close()
    return parser.result()


@dataclass(frozen=True)
class Case:
    id: int
    reporter: str  # CAP reporter slug, e.g. "f3d"
    volume: str
    file_name: str  # e.g. "0511-01"
    name: str
    name_abbreviation: str
    decision_date: str
    docket_number: str
    court: str
    court_abbreviation: str
    jurisdiction: str
    first_page: str
    last_page: str
    citations: tuple[str, ...]

    @property
    def path(self) -> str:
        return f"{self.reporter}/{self.volume}/{self.file_name}.md"

    @property
    def citation(self) -> str:
        year = self.decision_date[:4]
        cites = ", ".join(self.citations[:1])
        court = self.court_abbreviation
        court = "" if court in {"U.S.", "SCOTUS"} else f"{court} "
        return f"{self.name_abbreviation}, {cites} ({court}{year})"


def case_from_json(d: dict, reporter: str, volume: str) -> Case:
    return Case(
        id=int(d["id"]),
        reporter=reporter,
        volume=volume,
        file_name=d["file_name"],
        name=d.get("name") or "",
        name_abbreviation=d.get("name_abbreviation") or "",
        decision_date=d.get("decision_date") or "",
        docket_number=d.get("docket_number") or "",
        court=(d.get("court") or {}).get("name", ""),
        court_abbreviation=(d.get("court") or {}).get("name_abbreviation", ""),
        jurisdiction=(d.get("jurisdiction") or {}).get("name_long", ""),
        first_page=str(d.get("first_page") or ""),
        last_page=str(d.get("last_page") or ""),
        citations=tuple(c["cite"] for c in d.get("citations") or []),
    )


def render_case(case: Case, html: str) -> str:
    header = [
        f"# {case.citation}",
        "",
        f"Name: {case.name}",
        f"Citations: {'; '.join(case.citations)}",
        f"Court: {case.court} | Date: {case.decision_date} | Docket: {case.docket_number}",
        f"Pages: {case.first_page} to {case.last_page}; page breaks are marked [*n] in the text "
        f"(text after [*{case.first_page or 'n'}] is on that page; before the first marker, "
        f"page {case.first_page})",
        f"CAP ID: {case.id}",
        "",
        "---",
        "",
    ]
    return "\n".join(header + html_lines(html)) + "\n"


# --- download and build -----------------------------------------------------------------


def _get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError


@cache
def reporters_metadata() -> tuple[dict, ...]:
    return tuple(json.loads(_get(f"{BASE_URL}/ReportersMetadata.json")))


@cache
def volumes(reporter: str) -> tuple[str, ...]:
    """Volumes CAP publishes for a reporter (none if it has no listing)."""
    try:
        page = _get(f"{BASE_URL}/{reporter}/", retries=2).decode()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ()
        raise
    return tuple(dict.fromkeys(re.findall(rf"{BASE_URL}/{re.escape(reporter)}/(\d+)/'", page)))


def slugs_for(reporter_abbrev: str) -> list[str]:
    key = reporter_key(reporter_abbrev)
    return [r["slug"] for r in reporters_metadata() if reporter_key(r["short_name"]) == key]


def cited_volumes(citations: Iterable[str]) -> set[tuple[str, str]]:
    """(reporter slug, volume) for citation strings like "830 F.3d 514"."""
    out = set()
    rx = re.compile(
        r"(\d{1,4})\s+((?:[A-Z][A-Za-z.']*\s?){1,4}?(?:\d[a-z]{1,2}\.?)?)\s+(?:at\s+)?\d"
    )
    for c in citations:
        for m in rx.finditer(c):
            for slug in slugs_for(m.group(2)):
                out.add((slug, str(int(m.group(1)))))
    return out


def convert_volume(reporter: str, volume: str, out_root: Path) -> list[Case]:
    """Download one volume's zip and write its cases as Markdown."""
    data = _get(f"{BASE_URL}/{reporter}/{volume}.zip")
    cases = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        for n in sorted(names):
            if not (n.startswith("json/") and n.endswith(".json")):
                continue
            d = json.loads(z.read(n))
            case = case_from_json(d, reporter, volume)
            html_name = f"html/{case.file_name}.html"
            if html_name not in names:
                continue
            html = z.read(html_name).decode("utf-8", "replace")
            path = out_root / case.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_case(case, html), encoding="utf-8")
            cases.append(case)
    return cases


SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY, path TEXT, reporter TEXT, volume TEXT, name TEXT,
    name_abbreviation TEXT, decision_date TEXT, court TEXT, court_abbreviation TEXT,
    jurisdiction TEXT, first_page TEXT, last_page TEXT, citations TEXT
);
CREATE TABLE IF NOT EXISTS cites (key TEXT, case_id INTEGER, cite TEXT);
CREATE TABLE IF NOT EXISTS volumes (reporter TEXT, volume TEXT, cases INTEGER,
    PRIMARY KEY (reporter, volume));
"""


def build(targets: Iterable[tuple[str, str]], workers: int = 4) -> None:
    """Download and convert the given (reporter, volume) pairs, skipping ones done."""
    out_root = files_dir()
    out_root.mkdir(parents=True, exist_ok=True)
    path = catalog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    done = set(db.execute("SELECT reporter, volume FROM volumes"))
    todo = sorted(set(targets) - done, key=lambda t: (t[0], int(t[1])))
    print(f"{len(todo)} volumes to fetch ({len(done)} already done)", flush=True)

    def work(t: tuple[str, str]) -> tuple[tuple[str, str], list[Case] | Exception]:
        try:
            return t, convert_volume(*t, out_root)
        except Exception as e:  # recorded, retried on the next build
            return t, e

    with ThreadPoolExecutor(workers) as pool:
        for i, (t, result) in enumerate(pool.map(work, todo), 1):
            if isinstance(result, Exception):
                print(f"FAILED {t}: {result}", flush=True)
                continue
            db.executemany(
                "INSERT OR REPLACE INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        c.id, c.path, c.reporter, c.volume, c.name, c.name_abbreviation,
                        c.decision_date, c.court, c.court_abbreviation, c.jurisdiction,
                        c.first_page, c.last_page, json.dumps(c.citations),
                    )
                    for c in result
                ],
            )  # fmt: skip
            db.executemany(
                "INSERT INTO cites VALUES (?, ?, ?)",
                [(cite_key(x), c.id, x) for c in result for x in c.citations if cite_key(x)],
            )
            db.execute("INSERT INTO volumes VALUES (?, ?, ?)", (*t, len(result)))
            if i % 25 == 0 or i == len(todo):
                db.commit()
                print(f"{i}/{len(todo)} {t[0]} {t[1]}", flush=True)
    db.execute("CREATE INDEX IF NOT EXISTS cites_key ON cites (key)")
    db.commit()
    db.close()


def build_lookup_tables() -> None:
    """Case-name search (FTS5) and reporter abbreviation keys, for the cite command."""
    db = sqlite3.connect(catalog_path())
    db.executescript(
        "DROP TABLE IF EXISTS names; DROP TABLE IF EXISTS reporters;"
        "CREATE VIRTUAL TABLE names USING fts5(name_abbreviation, name, tokenize='porter');"
        "INSERT INTO names (rowid, name_abbreviation, name) "
        "SELECT id, name_abbreviation, name FROM cases;"
        "CREATE TABLE reporters (key TEXT, slug TEXT);"
    )
    db.executemany(
        "INSERT INTO reporters VALUES (?, ?)",
        [(reporter_key(r["short_name"]), r["slug"]) for r in reporters_metadata()],
    )
    db.execute("CREATE INDEX IF NOT EXISTS reporters_key ON reporters (key)")
    db.commit()
    db.close()


def lephantomcite_citations() -> Iterator[str]:
    from datasets import load_dataset

    for split in ("train", "test"):
        for ex in load_dataset("ai-law-society-lab/Legal_Phantom_Citation", split=split):
            yield from ex["citations_in_segment"]


def v0_targets() -> set[tuple[str, str]]:
    targets = {(r, v) for r in FULL_REPORTERS for v in volumes(r)}
    available = {}
    for slug, vol in cited_volumes(lephantomcite_citations()):
        if slug not in available:
            available[slug] = set(volumes(slug))
        if vol in available[slug]:
            targets.add((slug, vol))
    return targets


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        build([("f3d", "830")])
    else:
        build(v0_targets())
    build_lookup_tables()
