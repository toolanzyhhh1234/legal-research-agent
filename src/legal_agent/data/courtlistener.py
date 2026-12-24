"""Track C: what CourtListener lists at the citations CAP cannot resolve.

CAP's export leaves out some pages, mostly the tables of decisions without opinion (e.g.
688 F.2d 816 lists 25 cases decided without opinion; CAP's 688 F.2d jumps from page 814
to 853), and it stops around 2018. CourtListener (Free Law Project) holds CAP plus other
sources. Its citation lookup API returns the cases (name and date, no text) at a
reporter citation.

The citations looked up are the LePhantomCite citation strings (both splits, the field
`citations_in_segment`, as for the CAP volumes in legal_agent.data.cap) at whose first page
the CAP catalog has no case. They come from the text the agent sees, never from the gold
labels. The results are stored in data/courtlistener/lookup.json and, for `cite`, in
indexes/us-courtlistener.sqlite.

    COURT_LISTENER_API_KEY=... python -m legal_agent.data.courtlistener
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from legal_agent.data.cap import lephantomcite_citations
from legal_agent.data.oalc import ROOT
from legal_agent.tools.cite_cli import CITE, reporter_key

API = "https://www.courtlistener.com/api/rest/v4/citation-lookup/"
BATCH = 50  # the API looks up at most 60 valid citations a minute
LOOKUP = ROOT / "data" / "courtlistener" / "lookup.json"
INDEX = ROOT / "indexes" / "us-courtlistener.sqlite"
CAP_INDEX = ROOT / "indexes" / "us-cap.sqlite"


def key(vol: str | int, reporter: str, page: str | int) -> str:
    """The key cite_cli uses: "688 f2d 816"."""
    return f"{int(vol)} {reporter_key(reporter)} {int(page)}"


def first_page_cites(strings: Iterable[str]) -> dict[str, str]:
    """key -> "vol Reporter page" for each citation to a first page (not "at" pincites)."""
    out: dict[str, str] = {}
    for s in strings:
        for m in CITE.finditer(" ".join(s.split())):
            if " at " in m.group(0):
                continue
            vol, rep, page, _ = m.groups()
            out.setdefault(key(vol, rep, page), f"{int(vol)} {rep.strip()} {int(page)}")
    return out


def unresolved(cites: dict[str, str], cap_index: Path = CAP_INDEX) -> dict[str, str]:
    """The citations at whose first page the CAP catalog has no case."""
    db = sqlite3.connect(f"{cap_index.resolve().as_uri()}?mode=ro", uri=True)
    held = {k for (k,) in db.execute("SELECT DISTINCT key FROM cites")}
    return {k: c for k, c in cites.items() if k not in held}


def _post(text: str, token: str) -> list[dict]:
    req = urllib.request.Request(
        API,
        data=urllib.parse.urlencode({"text": text}).encode(),
        headers={"Authorization": f"Token {token}", "User-Agent": "legal-research-agent"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(65)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("CourtListener lookup failed after retries")


def _cluster(c: dict) -> dict:
    return {
        "id": c.get("id"),
        "case_name": c.get("case_name"),
        "date_filed": c.get("date_filed"),
        "citations": [f"{x['volume']} {x['reporter']} {x['page']}" for x in c.get("citations", [])],
        "precedential_status": c.get("precedential_status"),
        "url": c.get("absolute_url"),
    }


def fetch(cites: dict[str, str], token: str, path: Path = LOOKUP) -> dict[str, dict]:
    """Look up each citation (resuming from `path`), BATCH at a time, one batch a minute."""
    done: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
    todo = [(k, c) for k, c in cites.items() if k not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        text, starts = "", {}
        for k, c in batch:
            starts[len(text)] = k
            text += c + "; "
        started = time.monotonic()
        for r in _post(text, token):
            k = starts.get(r.get("start_index"))
            if k is None:
                continue
            done[k] = {
                "query": cites[k],
                "status": r.get("status"),
                "error": r.get("error_message") or "",
                "clusters": [_cluster(c) for c in r.get("clusters", [])],
                "fetched": datetime.now(UTC).date().isoformat(),
            }
        for k, c in batch:  # not parsed as a case citation (e.g. a statute)
            done.setdefault(k, {"query": c, "status": None, "error": "not parsed", "clusters": []})
        path.write_text(json.dumps(done, indent=1, sort_keys=True))
        print(f"{min(i + BATCH, len(todo))}/{len(todo)} looked up", flush=True)
        if i + BATCH < len(todo):
            time.sleep(max(0.0, 62 - (time.monotonic() - started)))
    return done


def build_index(done: dict[str, dict], path: Path = INDEX) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute(
        "CREATE TABLE lookups (key TEXT PRIMARY KEY, query TEXT, status INTEGER, error TEXT)"
    )
    db.execute(
        "CREATE TABLE clusters (key TEXT, name TEXT, date TEXT, citations TEXT, status TEXT)"
    )
    for k, r in done.items():
        db.execute(
            "INSERT INTO lookups VALUES (?, ?, ?, ?)", (k, r["query"], r["status"], r["error"])
        )
        for c in r["clusters"]:
            db.execute(
                "INSERT INTO clusters VALUES (?, ?, ?, ?, ?)",
                (
                    k,
                    c["case_name"],
                    c["date_filed"],
                    "; ".join(c["citations"]),
                    c["precedential_status"],
                ),
            )
    db.execute("CREATE INDEX clusters_key ON clusters (key)")
    db.commit()
    db.close()
    tmp.replace(path)


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("COURT_LISTENER_API_KEY")
    if not token:
        raise SystemExit("Set COURT_LISTENER_API_KEY (e.g. in .env).")
    todo = unresolved(first_page_cites(lephantomcite_citations()))
    print(f"{len(todo)} citations CAP cannot resolve", flush=True)
    build_index(fetch(todo, token))
    print(f"wrote {LOOKUP} and {INDEX}")


if __name__ == "__main__":
    main()
