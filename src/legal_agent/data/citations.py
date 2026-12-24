"""Citations in the subset's decisions, resolved to its documents.

Three parts:

- Section segmentation of legislation: the line span of each numbered section
  in the Markdown file. Headings are a number at the start of a line, then the
  heading text: "5B General principles" (NSW, Qld), "25  Exercise of ..."
  (Cth), "5. Application ..." (WA, Tas), "1—Short title" (SA). A heading line
  followed directly by another heading, or by a Part/Division/Schedule line, is
  a table-of-contents entry and is skipped; of the rest, the first occurrence
  of each number is the section (later ones are usually schedule items).
- Extraction from decisions: medium-neutral citations ("[2019] NSWCA 123"),
  law report citations ("(2007) 71 NSWLR 61", "193 CLR 72") and section
  references to named legislation ("s 5B of the Civil Liability Act 2002
  (NSW)", "Civil Liability Act 2002 (NSW) ss 5B, 5D"), each with the paragraph
  [n] it is in, or the header field it is listed in: NSW Caselaw's "Legislation
  Cited:" and "Cases Cited:", the Federal Court's "Legislation:" and "Cases
  cited:". Short titles the decision defines ("Fair Work Act 2009 (Cth) (FW
  Act)", then "s 562 of the FW Act") are followed; other references that do not
  name the legislation ("s 5B" alone, or "the Act" never defined) are not.
- Resolution: a medium-neutral citation to the subset document with that
  citation; a report citation through parallel citations seen anywhere in the
  subset ("(2007) 71 NSWLR 61; [2007] NSWCA 369"); a legislation title, with its
  jurisdiction (taken from the decision's jurisdiction when not stated and the
  title exists in several), to the subset's in-force version, and a section to
  its line span.

Writes indexes/<subset>-citations.sqlite.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from legal_agent.data.oalc_subset import export_subset, index_path

# --- legislation sections ----------------------------------------------------------

SECTION_HEADING = re.compile(
    r"^(\d{1,4}[A-Z]{0,4}(?:\.\d{1,3}[A-Z]{0,2})?)(?:\.[ \t]+|[ \t]+|—|–)(?=[^\s\d])(.{1,250})$"
)
STRUCTURAL = re.compile(
    r"^(?:Part|PART|Division|DIVISION|Subdivision|Chapter|CHAPTER|Schedule|SCHEDULE|"
    r"Endnote|Notes?\b|Contents|Legislative history)\b"
)


@dataclass(frozen=True)
class Section:
    number: str
    heading: str
    line_start: int  # 1-based line numbers in the Markdown file, inclusive
    line_end: int


def sections(markdown: str) -> list[Section]:
    """Numbered sections of a legislation file, in order of appearance."""
    lines = markdown.split("\n")
    body = next((i + 1 for i, line in enumerate(lines) if line == "---"), 0)
    marks: list[tuple[int, str, str] | tuple[int, None, None]] = []
    for i in range(body, len(lines)):
        line = lines[i]
        if m := SECTION_HEADING.match(line):
            marks.append((i, m.group(1).rstrip("."), m.group(2).strip()))
        elif STRUCTURAL.match(line):
            marks.append((i, None, None))
    next_nonblank = {}
    j = len(lines)
    for i in range(len(lines) - 1, body - 1, -1):
        next_nonblank[i] = j
        if lines[i].strip():
            j = i
    mark_lines = {i for i, _, _ in marks}
    out: dict[str, Section] = {}
    real = []
    for i, number, heading in marks:
        if number is None:
            real.append((i, None, None))
            continue
        if next_nonblank.get(i) in mark_lines or next_nonblank.get(i) == len(lines):
            continue  # table of contents
        real.append((i, number, heading))
    for k, (i, number, heading) in enumerate(real):
        if number is None or number in out:
            continue
        end = real[k + 1][0] if k + 1 < len(real) else len(lines)
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        out[number] = Section(number, heading, i + 1, end)
    return list(out.values())


# --- extraction ------------------------------------------------------------------------

MNC = re.compile(r"\[(\d{4})\]\s+([A-Z][A-Za-z]{1,11})\s+(\d{1,5})\b")
REPORT_SERIES = (
    "CLR|ALR|ALJR|FCR|NSWLR|VR|Qd R|SASR|WAR|Tas R|ACTR|NTLR|FLR|IR|IPR|ACSR|ACLC|"
    "A Crim R|ALD|AC|QB|KB|Ch|WLR|All ER|Fam LR|ATR|ATC|LGERA|BPR|MVR|NSWR|SR \\(NSW\\)|"
    "IRCA|AILR|AIPC|ACLR|TPR|FCAFC"
)
REPORT = re.compile(r"(?:[(\[](\d{4})[)\]]\s+)?(\d{1,4})\s+(" + REPORT_SERIES + r")\s+(\d{1,5})\b")
JURIS = {
    "Cth": "commonwealth",
    "NSW": "new_south_wales",
    "Qld": "queensland",
    "WA": "western_australia",
    "SA": "south_australia",
    "Tas": "tasmania",
    "NI": "norfolk_island",
    "Vic": "victoria",
    "ACT": "australian_capital_territory",
    "NT": "northern_territory",
    "NZ": "new_zealand",
    "UK": "united_kingdom",
    "Imp": "united_kingdom",
}
_TITLE_WORD = r"(?:[A-Z][\w'’\-]*|\([A-Z][\w'’\- ]*\)|and|of|the|for|to|in|on|or|&)"
LEG_TITLE = (
    r"((?:[A-Z][\w'’\-]*\s+)(?:" + _TITLE_WORD + r"\s+){0,14}?"
    r"(?:Act|Regulations?|Rules|Ordinance|Code|Law)\s+(\d{4}))"
    r"(?:\s*\((" + "|".join(JURIS) + r")\))?"
)
PROVISION = r"\d{1,4}[A-Z]{0,4}(?:\.\d{1,3}[A-Z]{0,2})?(?:\([0-9A-Za-z]{1,6}\))*"
PROVISION_LIST = PROVISION + r"(?:\s*(?:,|and|or|&|to|-|–)\s*" + PROVISION + r")*"
SECTION_WORD = r"(?:ss?|sections?|Sections?)\.?"
# "s 5B of the Civil Liability Act 2002 (NSW)"
SECTION_OF = re.compile(
    r"\b" + SECTION_WORD + r"\s+(" + PROVISION_LIST + r")\s+(?:of|in)\s+(?:the\s+)?" + LEG_TITLE
)
# "Civil Liability Act 2002 (NSW) s 5B" or ", ss 5B and 5D"
TITLE_SECTION = re.compile(
    LEG_TITLE + r"(?:\s*[,:–-])?\s+" + SECTION_WORD + r"\s+(" + PROVISION_LIST + r")"
)
# A legislation title on its own (header lists may name an Act without sections).
TITLE_ONLY = re.compile(LEG_TITLE)
PROVISION_TOKEN = re.compile(PROVISION)
# A defined short title: "Fair Work Act 2009 (Cth) (FW Act)", "... (the "Act")".
SHORT_TITLE = re.compile(
    LEG_TITLE + r"\s*\((?:the\s+)?[\"“'‘]?([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,3})[\"”'’]?\)"
)

PARA = re.compile(r"^\[(\d{1,4})\] ")
HEADER_FIELDS = {
    "Legislation Cited:": "legislation",
    "Legislation:": "legislation",
    "Cases Cited:": "cases",
    "Cases cited:": "cases",
}
FIELD_LINE = re.compile(r"^([A-Z][A-Za-z()' /-]{2,40}):(?:\s|$)")


@dataclass(frozen=True)
class CaseCite:
    line: int  # 1-based
    para: int | None  # None in the header
    field: str | None  # "cases" or "legislation" header field, else None
    kind: str  # "mnc" or "report"
    key: str  # "[2019] NSWCA 123" or "71 NSWLR 61"
    raw: str
    parallel: str | None = None  # the other kind's key, when cited side by side


@dataclass(frozen=True)
class LegCite:
    line: int
    para: int | None
    field: str | None
    title: str  # "Civil Liability Act 2002"
    jurisdiction: str | None  # stated in the citation, e.g. "new_south_wales"
    section: str | None  # "5B" (subsections dropped), or None for the Act alone
    raw: str


def mnc_key(year: str, court: str, number: str) -> str:
    return f"[{year}] {court} {int(number)}"


def report_key(volume: str, series: str, page: str) -> str:
    return f"{int(volume)} {series} {int(page)}"


def section_numbers(provisions: str) -> list[str]:
    """Section numbers in "5B(1)(a), 5C and 5D", without subsections, in order.

    A range "5B to 5D" gives its endpoints only.
    """
    out = []
    for m in PROVISION_TOKEN.finditer(provisions):
        number = re.match(r"\d{1,4}[A-Z]{0,4}(?:\.\d{1,3}[A-Z]{0,2})?", m.group(0)).group(0)
        if number not in out:
            out.append(number)
    return out


def _lines(markdown: str) -> Iterator[tuple[int, int | None, str | None, str]]:
    """(line number, paragraph, header field, text) for each line after the header block."""
    lines = markdown.split("\n")
    start = next((i + 1 for i, line in enumerate(lines) if line == "---"), 0)
    para, field, in_body = None, None, False
    for i in range(start, len(lines)):
        line = lines[i]
        if m := PARA.match(line):
            para, field, in_body = int(m.group(1)), None, True
        elif not in_body:
            if m := FIELD_LINE.match(line):
                field = HEADER_FIELDS.get(m.group(1) + ":")
            elif line.strip() and not line.startswith(" "):
                field = None  # an unindented line ends a field's continuation lines
        yield i + 1, para, field, line


def short_titles(markdown: str) -> dict[str, tuple[str, str | None, int]]:
    """Short titles a decision defines for legislation, with the line defining them:
    {"FW Act": ("Fair Work Act 2009", "commonwealth", 120)}. The first definition
    of a short title wins."""
    out: dict[str, tuple[str, str | None, int]] = {}
    for i, line in enumerate(markdown.split("\n"), 1):
        for m in SHORT_TITLE.finditer(line):
            alias = m.group(4)
            if alias in JURIS or alias in {"QLD", "CTH", "TAS", "VIC"} or alias in out:
                continue
            out[alias] = (clean_title(m.group(1)), JURIS.get(m.group(3)), i)
    return out


def _alias_patterns(aliases) -> tuple[re.Pattern, re.Pattern] | None:
    if not aliases:
        return None
    # A one-word alias ("Act", "Code") only after "the": "Interpretation Act, s 5"
    # is not the defined Act.
    names = "|".join(
        re.escape(a) if " " in a or a.isupper() else r"(?<=[Tt]he )" + re.escape(a)
        for a in sorted(aliases, key=len, reverse=True)
    )
    of = re.compile(
        r"\b" + SECTION_WORD + r"\s+(" + PROVISION_LIST + r")\s+(?:of|in)\s+(?:the\s+)?"
        r"(" + names + r")(?![\w(])"
    )
    before = re.compile(
        r"(?<![\w])("
        + names
        + r")(?:\s*[,:–-])?\s+"
        + SECTION_WORD
        + r"\s+("
        + PROVISION_LIST
        + r")"
    )
    return of, before


PARALLEL_GAP = re.compile(r"[\s;,]*")


def extract(markdown: str) -> tuple[list[CaseCite], list[LegCite]]:
    cases: list[CaseCite] = []
    legs: list[LegCite] = []
    aliases = short_titles(markdown)
    alias_rx = _alias_patterns(aliases)
    for n, para, field, line in _lines(markdown):
        if para is None and field is None:
            continue  # header block outside the citation fields
        here = [
            (m.start(), m.end(), "mnc", mnc_key(*m.groups()), m.group(0))
            for m in MNC.finditer(line)
        ]
        here += [
            (
                m.start(),
                m.end(),
                "report",
                report_key(m.group(2), m.group(3), m.group(4)),
                m.group(0),
            )
            for m in REPORT.finditer(line)
        ]
        here.sort()
        # Parallel citations of one case: an MNC and a report separated only by
        # punctuation ("[2004] NSWCCA 131; (2004) 60 NSWLR 1"), not by another name.
        parallel: dict[int, str] = {}
        for i, (a, b) in enumerate(zip(here, here[1:], strict=False)):
            if {a[2], b[2]} == {"mnc", "report"} and PARALLEL_GAP.fullmatch(line[a[1] : b[0]]):
                parallel.setdefault(i, b[3])
                parallel.setdefault(i + 1, a[3])
        for i, (_s, _e, kind, key, raw) in enumerate(here):
            cases.append(CaseCite(n, para, field, kind, key, raw, parallel.get(i)))
        found = []  # (title, jurisdiction, provisions, raw)
        for m in SECTION_OF.finditer(line):
            provisions, title, _year, juris = m.groups()
            found.append((clean_title(title), JURIS.get(juris), provisions, m.group(0)))
        for m in TITLE_SECTION.finditer(line):
            title, _year, juris, provisions = m.groups()
            found.append((clean_title(title), JURIS.get(juris), provisions, m.group(0)))
        if alias_rx and para is not None:
            for alias, provisions, m in [
                *((m.group(2), m.group(1), m) for m in alias_rx[0].finditer(line)),
                *((m.group(1), m.group(2), m) for m in alias_rx[1].finditer(line)),
            ]:
                title, juris, defined_at = aliases[alias]
                if defined_at <= n:
                    found.append((title, juris, provisions, m.group(0)))
        seen = set()
        for title, juris, provisions, raw in found:
            for number in section_numbers(provisions):
                if (title, number) not in seen:
                    seen.add((title, number))
                    legs.append(LegCite(n, para, field, title, juris, number, raw))
        if field == "legislation":
            for m in TITLE_ONLY.finditer(line):
                title = clean_title(m.group(1))
                if not any(t == title for t, _ in seen):
                    seen.add((title, None))
                    legs.append(
                        LegCite(n, para, field, title, JURIS.get(m.group(3)), None, m.group(0))
                    )
    return cases, legs


_LEADING = re.compile(r"^(?:(?:The|the|See|see|Under|under|In|in|And|and|Of|of|Cf|cf)\s+)+")


def clean_title(title: str) -> str:
    title = _LEADING.sub("", " ".join(title.split()))
    return title.replace("’", "'")


# Titles cited by a name other than the corpus document's.
TITLE_ALIASES = {"criminal code 1995": "criminal code act 1995"}


def title_key(title: str) -> str:
    """Normalised legislation title: no jurisdiction, case, quotes or spacing."""
    title = re.sub(r"\s*\((?:" + "|".join(JURIS) + r")\)\s*$", "", title)
    key = " ".join(title.replace("’", "'").lower().split())
    return TITLE_ALIASES.get(key, key)


# --- resolution and the database ----------------------------------------------------


def resolve_title(title: str, by_title: dict[str, dict[str, str]]) -> dict[str, str]:
    """Documents (by jurisdiction) with this title, dropping leading words that are
    not part of it ("Pursuant to the Civil Liability Act 2002")."""
    words = title.split()
    for i in range(len(words) - 2):
        if found := by_title.get(title_key(" ".join(words[i:]))):
            return found
    return {}


def citations_path(name: str) -> Path:
    return index_path(name).with_name(f"{name}-citations.sqlite")


SCHEMA = """
CREATE TABLE sections (
    version_id TEXT, number TEXT, heading TEXT, line_start INTEGER, line_end INTEGER,
    PRIMARY KEY (version_id, number)
);
CREATE TABLE case_cites (
    src TEXT, line INTEGER, para INTEGER, field TEXT, kind TEXT, key TEXT, raw TEXT,
    target TEXT
);
CREATE TABLE leg_cites (
    src TEXT, line INTEGER, para INTEGER, field TEXT, title TEXT, jurisdiction TEXT,
    jurisdiction_inferred INTEGER, section TEXT, raw TEXT, target TEXT,
    target_line INTEGER
);
CREATE TABLE report_aliases (report TEXT, mnc TEXT, n INTEGER);
"""


def build_citations(name: str = "oalc-s1", rebuild: bool = False) -> Path:
    """Segment the subset's legislation, extract its decisions' citations, resolve them."""
    out = citations_path(name)
    if out.exists() and not rebuild:
        return out
    root, index = export_subset(name)
    idx = sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)
    docs = idx.execute("SELECT version_id, path, citation, type, jurisdiction FROM docs").fetchall()
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)

    by_mnc: dict[str, str] = {}
    by_title: dict[str, dict[str, str]] = defaultdict(dict)  # title -> jurisdiction -> id
    section_line: dict[tuple[str, str], int] = {}
    for vid, path, citation, doc_type, juris in docs:
        if doc_type == "decision":
            if m := MNC.search(citation):
                by_mnc.setdefault(mnc_key(*m.groups()), vid)
            continue
        by_title[title_key(citation)].setdefault(juris, vid)
        if doc_type != "primary_legislation":
            continue
        secs = sections((root / path).read_text(encoding="utf-8"))
        db.executemany(
            "INSERT INTO sections VALUES (?, ?, ?, ?, ?)",
            [(vid, s.number, s.heading, s.line_start, s.line_end) for s in secs],
        )
        section_line.update({(vid, s.number): s.line_start for s in secs})

    extracted = []
    aliases: Counter[tuple[str, str]] = Counter()
    for vid, path, _citation, doc_type, juris in docs:
        if doc_type != "decision":
            continue
        cases, legs = extract((root / path).read_text(encoding="utf-8"))
        extracted.append((vid, juris, cases, legs))
        for c in cases:
            if c.kind == "report" and c.parallel:
                aliases[(c.key, c.parallel)] += 1
    # A report resolves to the medium-neutral citation it is most often paired with.
    report_to_mnc: dict[str, str] = {}
    for (rep, mnc), _n in sorted(aliases.items(), key=lambda x: -x[1]):
        report_to_mnc.setdefault(rep, mnc)
    db.executemany(
        "INSERT INTO report_aliases VALUES (?, ?, ?)",
        [(r, m, n) for (r, m), n in aliases.items()],
    )

    for vid, juris, cases, legs in extracted:
        rows = []
        for c in cases:
            mnc = c.key if c.kind == "mnc" else report_to_mnc.get(c.key)
            target = by_mnc.get(mnc) if mnc else None
            if target == vid:
                continue  # the decision's own citation
            rows.append((vid, c.line, c.para, c.field, c.kind, c.key, c.raw, target))
        db.executemany("INSERT INTO case_cites VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        rows = []
        for g in legs:
            options = resolve_title(g.title, by_title)
            j, inferred = g.jurisdiction, 0
            if j is None:
                if len(options) == 1:
                    j = next(iter(options))
                elif juris in options:
                    j, inferred = juris, 1
            target = options.get(j) if j else None
            line = section_line.get((target, g.section)) if target and g.section else None
            rows.append(
                (vid, g.line, g.para, g.field, g.title, j, inferred, g.section, g.raw, target, line)
            )
        db.executemany("INSERT INTO leg_cites VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    db.executescript(
        "CREATE INDEX case_target ON case_cites (target);"
        "CREATE INDEX case_src ON case_cites (src);"
        "CREATE INDEX leg_target ON leg_cites (target, section);"
        "CREATE INDEX leg_src ON leg_cites (src);"
    )
    db.commit()
    db.close()
    tmp.replace(out)
    return out


if __name__ == "__main__":
    import sys

    print(build_citations(sys.argv[1] if len(sys.argv) > 1 else "oalc-s1", rebuild=True))
