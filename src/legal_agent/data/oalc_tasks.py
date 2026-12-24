"""Deterministic Track B tasks, generated from the citation database.

Three kinds, each with an exact answer:

- resolve: "Which decision is reported at 71 NSWLR 61?" Gold: the medium-neutral
  citation of the subset decision that the report citation is paired with, in
  every parallel citation in the subset ("(2007) 71 NSWLR 61; [2007] NSWCA
  369"), at least twice.
- section: 'Which section of the Civil Liability Act 2002 (NSW) is headed
  "General principles"?' Gold: the section number. The heading is unique in
  the Act, and not a generic one (Definitions, Short title, ...).
- citing: "Which decisions of the NSW Court of Appeal given in 2022 cite
  section 5B of the Civil Liability Act 2002 (NSW)?" Gold: every subset decision
  of that court and year that cites the section by number and named Act, in its
  "Legislation Cited" header or its paragraphs (2 to 5 decisions; 2020 to 2024,
  the years the subset holds in full). "Cite" rather
  than "apply": a citation is what can be checked deterministically. Kept only
  if a looser reading gives the same set: no other decision of that court and
  year (by decision date or by citation year) mentions the section number
  anywhere in a text that also names the legislation (may_cite), as in "other
  sections of the Crimes Act including ss 61I, 61J", "Sections 50 and 51" after
  naming the Bail Act, "s 4.15(1)" paragraphs after defining "EPA Act",
  "s.28A(2)", "(s188 Crimes Act 1900)" in a sentencing table, a headnote, or
  "the Criminal Code (Cth)". About one in six decisions a careful reader would
  count is cited only in such ways, which exact-set scoring cannot allow. The
  filter favours distinctive section numbers (4.15, 88B) over common ones (5).
  (The first version of this filter missed most of those forms; the A3 agent
  found the decisions it let through, 9 of 100 items. See docs/results/australian-corpus.md.)

Items are sampled with a fixed seed, so the file is reproducible from the
subset. Written to data/oalc/tasks-<subset>.jsonl.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import defaultdict
from functools import cache
from pathlib import Path

from legal_agent.data.citations import MNC, build_citations, mnc_key, short_titles, title_key
from legal_agent.data.oalc import ROOT
from legal_agent.data.oalc_subset import files_dir, index_path

COURTS = {
    "NSWCA": "NSW Court of Appeal",
    "NSWCCA": "NSW Court of Criminal Appeal",
    "FCAFC": "Full Court of the Federal Court of Australia",
}
GENERIC_HEADINGS = re.compile(
    r"^(short title|name of act|citation|commencement|definitions?|interpretation|"
    r"dictionary|regulations|act binds the crown|repeals?|savings|transitional|"
    r"notes?|purpose|objects?|application)\b|repealed|omitted|\(no heading\)",
    re.IGNORECASE,
)
AMENDING = re.compile(r"\b(Amendment|Repeal|Validation)\b|\(Consequential", re.IGNORECASE)
INSTRUCTION = re.compile(
    r"^(After|Before|At the end|Section|Subsection|Paragraph|Clause|Omit|Insert|Repeal|"
    r"Substitute|Schedule|Item|In the|The amendments)\b"
)
# Years whose decisions of these courts the subset holds in full (OALC to March 2025).
CITING_YEARS = ("2020", "2021", "2022", "2023", "2024")
SECTION_JURISDICTIONS = ("cth", "nsw", "qld", "wa", "sa", "tas")
FORMATS = {
    "resolve": "End your answer with a line of the form: ANSWER: <medium-neutral citation>",
    "section": "End your answer with a line of the form: ANSWER: <section number>",
    "citing": (
        "End your answer with a line of the form: ANSWER: <medium-neutral citations, "
        "separated by semicolons>"
    ),
}


def the(title: str) -> str:
    return title if title.startswith("The ") else f"the {title}"


def tasks_path(name: str) -> Path:
    return ROOT / "data" / "oalc" / f"tasks-{name}.jsonl"


def _resolve_items(db, mnc_of: dict[str, str], rng: random.Random, n: int) -> list[dict]:
    rows = db.execute(
        "SELECT report, MIN(mnc), SUM(n) FROM report_aliases GROUP BY report "
        "HAVING COUNT(DISTINCT mnc) = 1 AND SUM(n) >= 2 ORDER BY report"
    ).fetchall()
    rows = [r for r in rows if r[1] in mnc_of]
    items = []
    for report, mnc, pairs in rng.sample(rows, min(n, len(rows))):
        items.append(
            {
                "kind": "resolve",
                "question": f"Which decision in the corpus is reported at {report}? "
                "Give its medium-neutral citation.",
                "answer": mnc,
                "gold": [mnc],
                "metadata": {"report": report, "pairs": pairs, "version_id": mnc_of[mnc]},
            }
        )
    return items


def _section_items(db, docs: dict[str, tuple], rng: random.Random, n: int) -> list[dict]:
    by_act = defaultdict(list)
    for vid, number, heading, line in db.execute(
        "SELECT version_id, number, heading, line_start FROM sections ORDER BY version_id, rowid"
    ):
        by_act[vid].append((number, heading, line))
    # Principal Acts only: an amending Act's numbered items are amendments
    # ("After subsection 22(1):"), not sections. Taken in turn from each
    # jurisdiction, so Commonwealth Acts (half the subset's) do not dominate.
    by_juris = defaultdict(list)
    for vid, secs in sorted(by_act.items()):
        citation, doc_type, path = docs[vid]
        if len(secs) >= 20 and doc_type == "primary_legislation" and not AMENDING.search(citation):
            by_juris[path.split("/")[0]].append(vid)
    queues = [rng.sample(by_juris[j], len(by_juris[j])) for j in SECTION_JURISDICTIONS]
    order = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    items = []
    for vid in order:
        counts = defaultdict(int)
        for _, heading, _ in by_act[vid]:
            counts[heading.lower()] += 1
        options = [
            s
            for s in by_act[vid]
            if counts[s[1].lower()] == 1
            and not GENERIC_HEADINGS.search(s[1])
            and not INSTRUCTION.match(s[1])
            and len(s[1].split()) >= 3
            and not s[1].rstrip().endswith(tuple("0123456789:"))  # a contents page, an amendment
        ]
        if not options:
            continue
        number, heading, line = rng.choice(options)
        citation, _type, path = docs[vid]
        items.append(
            {
                "kind": "section",
                "question": f'Which section of {the(citation)} has the heading "{heading}"?',
                "answer": number,
                "gold": [number],
                "metadata": {"version_id": vid, "path": path, "line": line, "heading": heading},
            }
        )
        if len(items) == n:
            break
    return items


def may_cite(text: str, title: str, section: str) -> bool:
    """A loose reading: the decision, headnote and tables included, mentions the
    section number ("s 4.15(1)", "s.28A(2)", "s188", "ss 4.13 and 4.15", or the
    end of a long list of sections) and, anywhere, the legislation's name without
    its year ("Environmental Planning and Assessment Act"; "Criminal Code" for a
    Code Act) or a short title the decision defines for it ("EPA Act")."""
    t = title_key(title)
    name = re.sub(r"\s+\d{4}$", "", re.sub(r"\s*\([A-Za-z]+\)$", "", title))
    names = {name, re.sub(r"(Code) Act$", r"\1", name)}
    names |= {a for a, (full, _j, _l) in short_titles(text).items() if title_key(full) == t}
    if not re.search("|".join(re.escape(x) for x in names), text):
        return False
    mention = re.compile(
        r"\b(?:ss?|[Ss]ections?)\.?\s*"
        r"(?:[\w().-]+(?:,|\s+and|\s+or|\s+to)?\s+){0,40}?" + re.escape(section) + r"(?!\w|\.\d)"
    )
    return bool(mention.search(text))


def _citing_items(db, docs: dict[str, tuple], rng: random.Random, n: int, name: str) -> list[dict]:
    groups = defaultdict(set)
    rows = db.execute(
        "SELECT l.src, l.target, l.section, d.court, substr(d.date, 1, 4) "
        "FROM leg_cites l JOIN ix.docs d ON d.version_id = l.src "
        "WHERE l.target IS NOT NULL AND l.section IS NOT NULL AND l.target_line IS NOT NULL "
        f"AND d.court IN ({','.join('?' * len(COURTS))})",
        tuple(COURTS),
    )
    for src, target, section, court, year in rows:
        groups[(target, section, court, year)].add(src)
    keys = sorted(k for k, srcs in groups.items() if 2 <= len(srcs) <= 5 and k[3] in CITING_YEARS)
    root = files_dir(name)
    texts: dict[str, str] = {}

    def court_year(court: str, year: str) -> list[tuple[str, str]]:
        out = []
        for vid, path in db.execute(
            # "given in 2023": the decision date's year or the citation's
            # ([2023] NSWCCA 51 has orders of December 2022)
            "SELECT version_id, path FROM ix.docs WHERE court = ? "
            "AND (substr(date, 1, 4) = ? OR citation LIKE ?)",
            (court, year, f"%[{year}]%"),
        ):
            if vid not in texts:
                texts[vid] = (root / path).read_text(encoding="utf-8")
            out.append((vid, texts[vid]))
        return out

    items, used, dropped = [], set(), 0
    for key in rng.sample(keys, len(keys)):
        target, section, court, year = key
        if (target, section) in used:  # one question per section
            continue
        title = docs[target][0]
        loose = {vid for vid, text in court_year(court, year) if may_cite(text, title, section)}
        if not loose <= groups[key]:
            dropped += 1  # a looser reading of "cite" gives a different answer
            continue
        used.add((target, section))
        gold = sorted(mnc_key(*MNC.search(docs[s][0]).groups()) for s in groups[key])
        items.append(
            {
                "kind": "citing",
                "question": f"Which decisions of the {COURTS[court]} given in {year} cite "
                f"section {section} of {the(docs[target][0])}? List every one in the corpus.",
                "answer": "; ".join(gold),
                "gold": gold,
                "metadata": {
                    "version_id": target,
                    "section": section,
                    "court": court,
                    "year": year,
                    "sources": sorted(groups[key]),
                    "dropped_before": dropped,
                },
            }
        )
        if len(items) == n:
            break
    return items


def build_tasks(
    name: str = "oalc-s1", n_per_kind: int = 100, seed: int = 0, rebuild: bool = False
) -> Path:
    out = tasks_path(name)
    if out.exists() and not rebuild:
        return out
    db = sqlite3.connect(build_citations(name))
    db.execute("ATTACH ? AS ix", (str(index_path(name)),))
    docs = {
        vid: (citation, doc_type, path)
        for vid, citation, doc_type, path in db.execute(
            "SELECT version_id, citation, type, path FROM ix.docs"
        )
    }
    mnc_of = {}
    for vid, (citation, doc_type, _) in docs.items():
        if doc_type == "decision" and (m := MNC.search(citation)):
            mnc_of.setdefault(mnc_key(*m.groups()), vid)
    items = []
    for kind, make in [
        ("resolve", lambda r: _resolve_items(db, mnc_of, r, n_per_kind)),
        ("section", lambda r: _section_items(db, docs, r, n_per_kind)),
        ("citing", lambda r: _citing_items(db, docs, r, n_per_kind, name)),
    ]:
        for i, item in enumerate(make(random.Random(f"{seed}-{kind}"))):
            items.append({"id": f"{kind}-{i}", **item, "format": FORMATS[kind]})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    tmp.replace(out)
    return out


@cache
def task_rows(name: str = "oalc-s1") -> tuple[dict, ...]:
    with open(build_tasks(name), encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f)


# --- answer parsing and scoring -------------------------------------------------------

ANSWER_LINE = re.compile(r"^[^\w\n]*ANSWER[*_ \t]*:?[*_ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)


def answer_text(completion: str) -> str | None:
    """The text after the last "ANSWER:" line (may run onto following lines)."""
    matches = list(ANSWER_LINE.finditer(completion))
    if not matches:
        return None
    return completion[matches[-1].start(1) :].strip()


def parse_answer(kind: str, completion: str) -> list[str]:
    text = answer_text(completion)
    if text is None:
        return []
    if kind == "section":
        m = re.search(
            r"(?:\b(?:s|ss|sec|section)\.?\s*)?(\d{1,4}[A-Za-z]{0,4}(?:\.\d{1,3}[A-Za-z]{0,2})?)(?![a-z])",
            text.split("\n")[0],
        )
        return [m.group(1).upper()] if m else []
    found = []
    for m in MNC.finditer(text):
        key = mnc_key(*m.groups())
        if key not in found:
            found.append(key)
    return found if kind == "citing" else found[:1]


def score_answer(kind: str, completion: str, gold: list[str]) -> dict[str, float]:
    """exact: the answer is exactly the gold (as a set for citing); precision,
    recall and f1 over the listed citations (equal to exact for one-answer kinds)."""
    got = parse_answer(kind, completion)
    g = {x.upper() for x in gold}
    p = {x.upper() for x in got}
    tp = len(g & p)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "exact": float(p == g),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "answered": float(bool(got)),
    }


if __name__ == "__main__":
    import sys

    print(build_tasks(sys.argv[1] if len(sys.argv) > 1 else "oalc-s1", rebuild=True))
