from legal_agent.data.oalc import Document, court_of
from legal_agent.data.oalc_parse import chunk, paragraph_starts, render_body
from legal_agent.data.oalc_subset import doc_path
from legal_agent.data.oalqa import normalise, shingles


def doc(**kw):
    base = dict(
        version_id="x", type="decision", jurisdiction="new_south_wales", source="nsw_caselaw",
        citation="Nguyen v Nguyen [2021] NSWCA 161", mime="text/html", date="2021-08-03",
        url="u", text="",
    )  # fmt: skip
    return Document(**{**base, **kw})


NSW = """Court of Appeal
Medium Neutral Citation: Nguyen v Nguyen [2021] NSWCA 161
Decision:  1. Appeal dismissed.
Judgment
1. THE COURT: First paragraph.
2. Second paragraph.
        "A block quote."
1. Third paragraph, numbering restarted after the quote.
"""

FCA = """FEDERAL COURT OF AUSTRALIA
1 First paragraph.
2 Second paragraph, citing (1936) 55 CLR 499.
55 CLR is not a paragraph.
3 Third paragraph.
"""


def test_nsw_paragraphs_are_counted_not_read():
    body, paras = render_body(NSW, "nsw_caselaw")
    assert [p.number for p in paras if p.number] == [1, 2, 3]
    assert "[3] Third paragraph" in body
    assert "Decision:  1. Appeal dismissed." in body  # cover page untouched
    assert body[paras[-1].start :].startswith("[3] Third")


def test_fca_paragraphs_follow_the_sequence():
    starts = paragraph_starts(FCA, "federal_court_of_australia")
    assert [n for _, n in starts] == [1, 2, 3]


def test_unparagraphed_sources_fall_back_to_blocks():
    body, paras = render_body(
        "Part 1\n\n1 Name of Act\nText.\n\n2 Commencement\n", "nsw_legislation"
    )
    assert body.startswith("Part 1") and all(p.number is None for p in paras) and len(paras) == 3


def test_chunks_cover_paragraphs_up_to_size():
    body, paras = render_body(NSW, "nsw_caselaw")
    chunks = chunk(body, paras, size=60)
    assert chunks[0].start == 0 and chunks[-1].end == paras[-1].end
    numbered = [c for c in chunks if c.first_para]
    assert numbered[0].first_para == 1 and numbered[-1].last_para == 3


def test_doc_paths():
    assert doc_path(doc()) == "nsw/decisions/NSWCA/2021/2021-nswca-161.md"
    act = doc(type="primary_legislation", source="nsw_legislation",
              citation="Civil Liability Act 2002 (NSW)")  # fmt: skip
    assert doc_path(act) == "nsw/legislation/acts/civil-liability-act-2002.md"
    inst = doc(type="secondary_legislation", jurisdiction="commonwealth",
               source="federal_register_of_legislation", citation="Privacy Regulation 2013 (Cth)")  # fmt: skip
    assert doc_path(inst) == "cth/legislation/instruments/privacy-regulation-2013.md"


def test_court_of():
    assert court_of("Shepherd v Watt [2022] FCAFC 78") == "FCAFC"
    assert court_of("Redland Tiles v Commissioner of Taxation (Cth)") is None


def test_normalise_and_shingles():
    assert normalise("The  court’s\n“order” – made") == 'the court\'s "order" - made'
    assert shingles("a b c d e f g h i j k l m n o p", n=8) == [
        "a b c d e f g h",
        "i j k l m n o p",
    ]


def test_small_and_odd_dev_samples(monkeypatch):
    from legal_agent.data import oalqa

    rows = [
        {
            "id": f"oalqa-{i}",
            "type": "decision" if i < 5 else "legislation",
            "citation": "AD/test" if i >= 10 else "Other",
        }
        for i in range(15)
    ]
    monkeypatch.setattr(oalqa, "dev_rows", lambda name: rows)
    for n in (1, 2, 5, 10):
        assert len(oalqa.sample_dev(n)) == n


def test_track_b_builders_start_from_an_empty_checkout(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict

    from legal_agent.data import citations, oalc_subset, oalqa
    from legal_agent.data.oalc import Catalog

    # A single local document exercises the full catalog and subset export.
    path = tmp_path / "corpus.jsonl"
    path.write_text(json.dumps(asdict(doc(text=NSW))) + "\n")
    catalog = Catalog(tmp_path / "catalog.sqlite", path)
    monkeypatch.setattr(oalc_subset, "ROOT", tmp_path)
    monkeypatch.setattr(oalc_subset, "Catalog", lambda: catalog)
    monkeypatch.setattr(oalc_subset, "oalqa_rows", lambda: [])
    monkeypatch.setattr(oalqa, "ROOT", tmp_path)
    monkeypatch.setattr(oalqa, "oalqa_rows", lambda: [])
    assert oalqa.build_dev_set().is_file()
    assert oalc_subset.index_path("oalc-s1").is_file()

    # A distinct subset makes the citation builder start without an index too.
    monkeypatch.setitem(oalc_subset.SUBSETS, "tiny", lambda catalog: ["x"])
    assert citations.build_citations("tiny").is_file()
    assert oalc_subset.index_path("tiny").is_file()
