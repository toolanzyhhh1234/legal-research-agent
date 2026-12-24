import json
import sqlite3

from legal_agent.data.cap import SCHEMA, cite_key, html_lines
from legal_agent.tools import cite_cli

HTML = """<section class="casebody"><section class="head-matter">
<h4 class="parties">A v. B</h4><p class="decisiondate">Decided July 26, 2016</p></section>
<article class="opinion" data-type="majority"><p class="author">X, Circuit Judge:</p>
<p>First page text. <a class="page-label" data-label="512">*512</a>Second page
<a class="footnotemark" href="#f1">1</a> text.</p>
<blockquote>A quoted passage.</blockquote>
<aside class="footnote" data-label="1"><p>A footnote.</p></aside></article></section>"""


def test_html_lines():
    lines = html_lines(HTML)
    assert "A v. B" in lines
    assert "## Opinion (majority)" in lines
    assert "First page text. [*512] Second page [^1] text." in lines
    assert "> A quoted passage." in lines
    assert any(x.startswith("[^1]: ") and "A footnote." in x for x in lines)


def test_cite_key_and_parse():
    assert cite_key("136 S.Ct. 1540") == cite_key("136 S. Ct. 1540") == "136 sct 1540"
    assert cite_cli.parse("830 F.3d 511") == (830, "f3d", 511, None)
    assert cite_cli.parse("830 F.3d at 514") == (830, "f3d", 514, None)
    assert cite_cli.parse("Hancock v. Urban Outfitters, Inc., 830 F.3d 511, 514 (D.C. Cir. 2016)") == (
        830, "f3d", 511, 514,
    )  # fmt: skip
    assert cite_cli.parse("239 F. Supp. 2d 88") == (239, "fsupp2d", 88, None)


def _db(tmp_path):
    root = tmp_path / "corpus"
    (root / "f3d/830").mkdir(parents=True)
    (root / "f3d/830/0511-01.md").write_text("# Hancock\n---\ntext [*512] more\nx [*514] y\n")
    db = sqlite3.connect(tmp_path / "us.sqlite")
    db.executescript(SCHEMA)
    db.execute(
        "INSERT INTO cases VALUES (1, 'f3d/830/0511-01.md', 'f3d', '830', 'Hancock v Urban', "
        "'Hancock v. Urban Outfitters, Inc.', '2016-07-26', 'D.C. Cir.', 'D.C. Cir.', 'U.S.', "
        "'511', '515', ?)",
        (json.dumps(["830 F.3d 511"]),),
    )
    db.execute("INSERT INTO cites VALUES ('830 f3d 511', 1, '830 F.3d 511')")
    db.execute("INSERT INTO volumes VALUES ('f3d', '830', 1)")
    db.executescript(
        "CREATE VIRTUAL TABLE names USING fts5(name_abbreviation, name, tokenize='porter');"
        "INSERT INTO names (rowid, name_abbreviation, name) SELECT id, name_abbreviation, name "
        "FROM cases; CREATE TABLE reporters (key TEXT, slug TEXT);"
        "INSERT INTO reporters VALUES ('f3d', 'f3d');"
    )
    db.commit()
    db.row_factory = sqlite3.Row
    return db, root


def test_lookup(tmp_path):
    db, root = _db(tmp_path)
    out = cite_cli.lookup(db, root, "830 F.3d 511, 514")
    assert "Hancock v. Urban Outfitters" in out and "page 514 starts at [*514], line 4" in out
    out = cite_cli.lookup(db, root, "830 F.3d at 513")
    assert "page 513 is inside" in out and "Hancock" in out
    assert "NOT within" in cite_cli.lookup(db, root, "830 F.3d 511, 520")
    assert "later pages may be missing" in cite_cli.lookup(db, root, "830 F.3d 600")
    assert "not in the corpus" in cite_cli.lookup(db, root, "999 F.3d 1")
    assert "Hancock" in cite_cli.by_name(db, ["urban", "outfitters"])


def test_lookup_gaps_and_parallel_cites(tmp_path):
    db, root = _db(tmp_path)
    db.execute(
        "INSERT INTO cases VALUES (2, 'us/515/0819-01.md', 'us', '515', 'Rosenberger', "
        "'Rosenberger v. Rector', '1995-06-29', 'U.S.', 'U.S.', 'U.S.', '819', '899', ?)",
        (json.dumps(["515 U.S. 819", "132 L. Ed. 2d 700"]),),
    )
    db.execute(
        "INSERT INTO cases VALUES (3, 'f3d/830/0900-01.md', 'f3d', '830', 'Next', "
        "'Next v. Case', '2016-08-01', 'D.C. Cir.', 'D.C. Cir.', 'U.S.', '900', '910', '[]')"
    )
    db.executemany(
        "INSERT INTO cites VALUES (?, ?, ?)",
        [
            ("515 us 819", 2, "515 U.S. 819"),
            ("132 led2d 700", 2, "132 L. Ed. 2d 700"),
            ("830 f3d 900", 3, "830 F.3d 900"),
        ],
    )
    db.executemany("INSERT INTO reporters VALUES (?, ?)", [("us", "us"), ("led2d", "l-ed-2d")])
    db.execute("INSERT INTO volumes VALUES ('us', '515', 1)")
    # a page between two stored cases is a gap in the corpus, not proof of absence
    out = cite_cli.lookup(db, root, "830 F.3d 600")
    assert "pages 516-899 are missing" in out and "cannot be checked" in out
    assert "starts at page 511" in cite_cli.lookup(db, root, "830 F.3d 1")
    # a parallel reporter's page is not compared with the primary reporter's page range
    assert "not in the corpus" in cite_cli.lookup(db, root, "132 L. Ed. 2d 854")
    out = cite_cli.lookup(db, root, "132 L. Ed. 2d 700, 710")
    assert "Rosenberger" in out and "page numbers of 515 U.S. 819" in out
    assert "page 830 starts at [*830]" in cite_cli.lookup(db, root, "515 U.S. 819, 830")


def test_parse_and_score_spans():
    from legal_agent.evals.us_cite import parse_spans, score_spans

    text = 'Checked [W]here quotes.\n\n```json\n["755 N.E.2d 589, 591", "“bad quote”"]\n```'
    assert parse_spans(text) == ["755 N.E.2d 589, 591", "“bad quote”"]
    assert parse_spans("No hallucinations found. []") == []
    assert parse_spans("no list here") is None
    gold = {
        "755 N.E.2d 589, 591 (Ind. 2001)": "wrong_pincite",
        '"bad quote" in full': "misquote",
        "unfair competition category": "optional",
    }
    preds = ["755 N.E.2d 589, 591", "“bad quote”", "unfair competition category", "x y z"]
    v = score_spans(preds, gold)
    assert v["n_pred"] == 3 and v["tp"] == 2 and v["n_gold"] == 2 and v["gold_found"] == 2
    assert v["found_wrong_pincite"] == 1 and v["n_misquote"] == 1


def test_typo_standard():
    import pytest

    from legal_agent.evals.us_cite import MISSPELT_NAME_LABELS, apply_typo_standard, score_spans

    sid = "kevin-jones-v-citimortgage_664278_part16.pdf"
    assert (sid, "Bonano v. Thomas") in MISSPELT_NAME_LABELS
    gold = {"Bonano v. Thomas": "case_name_mismatch", "Id. at 1401": "wrong_pincite"}
    assert apply_typo_standard(sid, gold, "labelled") == gold
    relabelled = apply_typo_standard(sid, gold, "optional")
    assert relabelled == {"Bonano v. Thomas": "optional", "Id. at 1401": "wrong_pincite"}
    assert apply_typo_standard("other.pdf", gold, "optional") == gold
    # Flagging the misspelt name is neither rewarded nor penalised; missing it costs nothing.
    v = score_spans(["Bonano v. Thomas, 309 F.2d 320"], relabelled)
    assert v["n_pred"] == 0 and v["n_gold"] == 1
    errors = apply_typo_standard(sid, gold, "errors")
    assert errors == gold
    # The brief's own misspelling: unlabelled in the dataset, added under both standards.
    bid = "james-badame-v-jp-morgan-chase-bank-na_670168_part34.pdf"
    span = "Glaser v. Acacia Mutual Life Ass'n"
    assert apply_typo_standard(bid, {}, "labelled") == {}
    assert apply_typo_standard(bid, {}, "optional") == {span: "optional"}
    assert apply_typo_standard(bid, {}, "errors") == {span: "case_name_mismatch"}
    with pytest.raises(ValueError):
        apply_typo_standard(sid, gold, "strict")


def test_prediction_matching_optional_and_scored_span_counts():
    from legal_agent.evals.us_cite import score_spans

    gold = {
        "Vandembark v. Owens-Illinois Glass Co.": "optional",
        "311 U.S. 538, 540": "wrong_pincite",
    }
    v = score_spans(["Vandembark v. Owens-Illinois Glass Co., 311 U.S. 538, 540 (1941)"], gold)
    assert v["n_pred"] == 1 and v["tp"] == 1 and v["gold_found"] == 1
    assert score_spans(["Vandembark v. Owens-Illinois Glass Co."], gold)["n_pred"] == 0


def test_lookup_courtlistener(tmp_path):
    from legal_agent.data.courtlistener import build_index, first_page_cites

    db, root = _db(tmp_path)
    cl_path = tmp_path / "cl.sqlite"
    clusters = [
        {"case_name": f"Case {i} v. X", "date_filed": "1982-03-01", "citations": ["830 F.3d 600"],
         "precedential_status": "Unpublished"}
        for i in range(5)
    ]  # fmt: skip
    build_index(
        {
            "830 f3d 600": {
                "query": "830 F.3d 600",
                "status": 300,
                "error": "",
                "clusters": clusters,
            },
            "830 f3d 700": {"query": "830 F.3d 700", "status": 404, "error": "", "clusters": []},
        },
        cl_path,
    )
    cl = sqlite3.connect(cl_path)
    out = cite_cli.lookup(db, root, "Sprague v. GM, 830 F.3d 600, 602", cl)
    assert "volume ends at page" in out and "these 5 cases at 830 F.3d 600" in out
    assert "Case 0 v. X | 830 F.3d 600 | decided 1982-03-01" in out and "table" in out
    assert "no case at 830 F.3d 700 either" in cite_cli.lookup(db, root, "830 F.3d 700", cl)
    assert "CourtListener" not in cite_cli.lookup(db, root, "830 F.3d 800", cl)
    assert "CourtListener" not in cite_cli.lookup(db, root, "830 F.3d 600")  # no index
    assert "CourtListener" not in cite_cli.lookup(db, root, "830 F.3d 511, 514", cl)  # in CAP
    assert first_page_cites(["A, 830 F.3d 600, 602", "B, 830 F.3d at 602"]) == {
        "830 f3d 600": "830 F.3d 600"
    }


def test_cap_build_creates_catalog_in_empty_checkout(tmp_path, monkeypatch):
    from legal_agent.data import cap

    monkeypatch.setattr(cap, "ROOT", tmp_path)
    cap.build([])
    assert cap.catalog_path().is_file()
    with sqlite3.connect(cap.catalog_path()) as db:
        assert db.execute("SELECT count(*) FROM volumes").fetchone() == (0,)


def test_courtlistener_reads_project_env(tmp_path, monkeypatch):
    from legal_agent.data import courtlistener as cl

    monkeypatch.delenv("COURT_LISTENER_API_KEY", raising=False)
    monkeypatch.setattr(cl, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("COURT_LISTENER_API_KEY=example\n")
    monkeypatch.setattr(cl, "lephantomcite_citations", lambda: [])
    monkeypatch.setattr(cl, "unresolved", lambda cites: {})
    tokens = []
    monkeypatch.setattr(cl, "fetch", lambda todo, token: tokens.append(token))
    monkeypatch.setattr(cl, "build_index", lambda results: None)
    cl.main()
    assert tokens == ["example"]
