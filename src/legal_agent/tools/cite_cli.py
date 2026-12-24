"""The `cite` command for the US sandbox: look up reporter citations and case names.

    cite 830 F.3d 511            the case at that citation
    cite "830 F.3d at 514"       the case containing page 514 of vol. 830 F.3d, and
                                 the line where page 514 starts in its file
    cite --name urban outfitters cases whose name contains these words

Standard library only (runs inside the sandbox). Reads the catalog built by
legal_agent.data.cap (cases, cites and names tables) and, if present, the CourtListener lookups
built by legal_agent.data.courtlistener: for a citation the corpus lacks, `cite` then also lists
the cases CourtListener has at it (names and dates only).
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from pathlib import Path

DEFAULT_INDEX = "/index/us-cap.sqlite"
DEFAULT_ROOT = "/corpus"
DEFAULT_CL_INDEX = "/index/us-courtlistener.sqlite"
MAX_RESULTS = 10
MAX_CL_RESULTS = 30

CITE = re.compile(
    r"(\d{1,4})\s+((?:[A-Z][A-Za-z.']*\s?){1,4}?(?:\d[a-z]{1,2}\.?)?)\s*(?:at\s+)?(\d{1,5})"
    r"(?:\s*,\s*(?:at\s+)?(\d{1,5}))?"
)


def reporter_key(reporter: str) -> str:
    return re.sub(r"[\s.]", "", reporter).lower()


def parse(text: str) -> tuple[int, str, int, int | None] | None:
    """(volume, reporter key, page, pin page) from "830 F.3d 511, 514",
    "830 F.3d at 514" (page is then the pin) or "830 F.3d 511"."""
    m = CITE.search(" ".join(text.split()))
    if not m:
        return None
    vol, rep, page, pin = m.groups()
    return int(vol), reporter_key(rep), int(page), int(pin) if pin else None


def _page(p: str) -> int | None:
    return int(p) if p and p.isdigit() else None


def marker_line(root: Path, path: str, page: int) -> int | None:
    try:
        with open(root / path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if f"[*{page}]" in line:
                    return i
    except OSError:
        return None
    return None


def covered(db, vol: int, rep: str) -> bool:
    """Whether the corpus holds this volume of the reporter."""
    return (
        db.execute(
            "SELECT 1 FROM volumes v JOIN reporters r ON r.slug = v.reporter "
            "WHERE r.key = ? AND v.volume = ?",
            (rep, str(vol)),
        ).fetchone()
        is not None
    )


def _prefix(db, prefix: str):
    return db.execute(
        "SELECT c.* FROM cites t JOIN cases c ON c.id = t.case_id WHERE t.key >= ? AND t.key < ?",
        (prefix, prefix + "\uffff"),
    )


def _slugs(db, rep: str) -> set[str]:
    return {r[0] for r in db.execute("SELECT slug FROM reporters WHERE key = ?", (rep,))}


def _spans(db, vol: int, slugs: set[str]) -> list[tuple[int, int, str]]:
    """(first page, last page, name) of the cases this volume holds, by first page."""
    spans = []
    for slug in slugs:
        for r in db.execute(
            "SELECT first_page, last_page, name_abbreviation FROM cases "
            "WHERE reporter = ? AND volume = ?",
            (slug, str(vol)),
        ):
            first, last = _page(r[0]), _page(r[1])
            if first is not None and last is not None:
                spans.append((first, last, r[2]))
    return sorted(spans)


def absence(db, vol: int, rep: str, slugs: set[str], page: int) -> str:
    """Why no case in the corpus contains this page. Cases in a complete volume are
    contiguous (in F.3d, 99.8% of gaps between cases are 0 or 1 page), so a page that no
    case contains is missing from the corpus copy of the volume, not proof of absence."""
    if not covered(db, vol, rep):
        return "this reporter volume is not in the corpus, so the citation cannot be checked here"
    spans = _spans(db, vol, slugs)
    before = [s for s in spans if s[1] < page]
    after = [s for s in spans if s[0] > page]
    if not before and not after:
        return "the corpus holds no paginated cases from this volume, so the citation cannot be checked here"
    if not before:
        return (
            f"the corpus copy of this volume starts at page {after[0][0]} ({after[0][2]}); "
            "earlier pages are missing, so the citation cannot be checked here"
        )
    end = max(s[1] for s in before)
    prev = next(s for s in reversed(before) if s[1] == end)
    if not after:
        return (
            f"the corpus copy of this volume ends at page {end} ({prev[2]}); later pages may "
            "be missing, so the citation cannot be checked here"
        )
    lo, hi = end + 1, after[0][0] - 1
    pages = f"page {lo} is" if lo == hi else f"pages {lo}-{hi} are"
    return (
        f"{pages} missing from the corpus copy of this volume (the case before, {prev[2]}, "
        f"ends at page {end}; the next, {after[0][2]}, starts at page {after[0][0]}), so the "
        "citation cannot be checked here"
    )


def courtlistener(cl, vol: int, rep: str, page: int) -> str:
    """What CourtListener lists at this citation's first page ("" if it was not asked or
    did not recognise the reporter)."""
    if cl is None:
        return ""
    k = f"{vol} {rep} {page}"
    row = cl.execute("SELECT query, status FROM lookups WHERE key = ?", (k,)).fetchone()
    if row is None or row[1] not in (200, 300, 404):
        return ""
    if row[1] == 404:
        return (
            f"\nCourtListener (a second case-law database, names and dates only) has no case "
            f"at {row[0]} either."
        )
    cases = cl.execute(
        "SELECT name, date, citations FROM clusters WHERE key = ? ORDER BY name", (k,)
    ).fetchall()
    lines = [f"  {n} | {c} | decided {d}" for n, d, c in cases[:MAX_CL_RESULTS]]
    if len(cases) > MAX_CL_RESULTS:
        lines.append(f"  ... and {len(cases) - MAX_CL_RESULTS} more")
    what = "this case" if len(cases) == 1 else f"these {len(cases)} cases"
    note = " (a page of a table of decisions without opinion)" if len(cases) > 3 else ""
    return (
        f"\nCourtListener (a second case-law database, names and dates only, no text) lists "
        f"{what} at {row[0]}{note}:\n" + "\n".join(lines)
    )


def lookup(db, root: Path, text: str, cl=None) -> str:
    parsed = parse(text)
    if not parsed:
        return f"Could not parse a reporter citation in {text!r} (expected e.g. 830 F.3d 511)."
    vol, rep, page, pin = parsed
    slugs = _slugs(db, rep)

    def primary(
        r,
    ) -> bool:  # the case's page numbers (and [*n] markers) are this reporter's
        return r["reporter"] in slugs and r["volume"] == str(vol)

    out = []
    exact = db.execute(
        "SELECT c.* FROM cites t JOIN cases c ON c.id = t.case_id WHERE t.key = ?",
        (f"{vol} {rep} {page}",),
    ).fetchall()
    target_page = pin or page
    rows = exact
    if not rows:  # a pincite ("830 F.3d at 514") or a page inside a case
        rows = [
            r
            for r in _prefix(db, f"{vol} {rep} ")
            if primary(r) and (_page(r["first_page"]) or 0) <= page <= (_page(r["last_page"]) or -1)
        ]
        if rows:
            out.append(f"No case starts at page {page}; page {page} is inside:")
    if not rows:
        return (
            f"No case found for {text.strip()}: {absence(db, vol, rep, slugs, page)}."
            + courtlistener(cl, vol, rep, page)
        )
    for r in rows[:MAX_RESULTS]:
        first, last = _page(r["first_page"]), _page(r["last_page"])
        out.append(
            f"{r['name_abbreviation']} | {'; '.join(eval_cites(r['citations']))} | "
            f"{r['court_abbreviation']} | {r['decision_date']}\n"
            f"  file: /corpus/{r['path']}  pages {r['first_page']}-{r['last_page']}"
        )
        if pin is not None or not exact:
            if not primary(r):
                out.append(
                    f"  page {target_page} cannot be checked: the file has the page numbers of "
                    f"{eval_cites(r['citations'])[0]}, not of this reporter"
                )
            elif first is not None and last is not None and not (first <= target_page <= last):
                out.append(f"  page {target_page} is NOT within this case (pages {first}-{last})")
            elif target_page == first:
                out.append(f"  page {target_page} is the first page (text before the first [*n])")
            else:
                line = marker_line(root, r["path"], target_page)
                where = f"line {line}" if line else "marker not found in the text"
                out.append(f"  page {target_page} starts at [*{target_page}], {where}")
    return "\n".join(out)


def eval_cites(raw: str) -> list[str]:
    import json

    try:
        return json.loads(raw)
    except ValueError:
        return [raw]


def by_name(db, words: list[str]) -> str:
    terms = [w for w in re.findall(r"[A-Za-z0-9']+", " ".join(words)) if len(w) > 1]
    if not terms:
        return "Give some words of the case name."
    query = " AND ".join(f'"{t}"' for t in terms)
    rows = db.execute(
        "SELECT c.* FROM names n JOIN cases c ON c.id = n.rowid WHERE names MATCH ? "
        "ORDER BY rank LIMIT ?",
        (query, MAX_RESULTS),
    ).fetchall()
    if not rows:
        return f"No case names contain all of: {' '.join(terms)}"
    return "\n".join(
        f"{r['name_abbreviation']} | {'; '.join(eval_cites(r['citations']))} | "
        f"{r['court_abbreviation']} | {r['decision_date']} | /corpus/{r['path']}"
        for r in rows
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cite", description=__doc__.split("\n\n")[0])
    p.add_argument("text", nargs="+", help="a reporter citation, or name words with --name")
    p.add_argument("--name", action="store_true", help="search case names instead")
    p.add_argument("--index", default=os.environ.get("LEGAL_AGENT_CITE_INDEX", DEFAULT_INDEX),
                   help=argparse.SUPPRESS)  # fmt: skip
    p.add_argument("--root", default=os.environ.get("LEGAL_AGENT_CITE_ROOT", DEFAULT_ROOT),
                   help=argparse.SUPPRESS)  # fmt: skip
    p.add_argument("--cl-index", default=os.environ.get("LEGAL_AGENT_CL_INDEX", DEFAULT_CL_INDEX),
                   help=argparse.SUPPRESS)  # fmt: skip
    args = p.parse_args(argv)
    uri = f"{Path(args.index).resolve().as_uri()}?mode=ro&immutable=1"
    db = sqlite3.connect(uri, uri=True)
    db.row_factory = sqlite3.Row
    cl = None
    if Path(args.cl_index).is_file():
        cl = sqlite3.connect(
            f"{Path(args.cl_index).resolve().as_uri()}?mode=ro&immutable=1", uri=True
        )
    if args.name:
        print(by_name(db, args.text))
    else:
        print(lookup(db, Path(args.root), " ".join(args.text), cl))
    return 0


if __name__ == "__main__":
    sys.exit(main())
