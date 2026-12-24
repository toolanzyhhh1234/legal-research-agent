from legal_agent.data.citations import extract, resolve_title, section_numbers, sections, title_key

ACT = """# Civil Liability Act 2002 (NSW)

ID: x
---

Civil Liability Act 2002 No 22

Part 1 Preliminary

1 Name of Act
    This Act is the Civil Liability Act 2002.

5B General principles
    (1) A person is not negligent ...

    (2) In determining ...
Part 2 Damages
5C Other principles
    In proceedings ...
"""

CTH_TOC = """# X Act 1976 (Cth)
---
Contents
1 Short title
2 Commencement
Part I—Preliminary
1  Short title
 This Act may be cited as the X Act 1976.
2  Commencement
 This Act commences on Royal Assent.
"""

DECISION = """# Nguyen v Nguyen [2021] NSWCA 161

ID: x
---

Medium Neutral Citation:  Nguyen v Nguyen [2021] NSWCA 161
Legislation Cited:        Conveyancing Act 1919 (NSW) s 66G
                          Crimes Act 1900 (NSW) – ss 33B(1)(a), 93GA(1)
                          Uniform Civil Procedure Rules 2005 (NSW) rr 51.8, 51.9(1)
Cases Cited:              Tomko v Palasty (No 2) (2007) 71 NSWLR 61; [2007] NSWCA 369
Category:                 Principal judgment

Judgment
[1] THE COURT: See ss 56-60 of the Civil Procedure Act 2005 (NSW) and [2019] NSWSC 131.
[2] Under the Civil Liability Act 2002 (NSW), ss 5B(1)(a) and 5D, and s 5O of the Act.
[3] The Fair Work Act 2009 (Cth) (FW Act) applies. Section 562 of the FW Act and FW Act, s 570.
[4] The Workers Compensation Act 1987 (NSW) (the Act) s 9, the Act, s 10, Interpretation Act, s 5.
[5] See R v Moffitt (1990) 20 NSWLR 114; Regina v Way [2004] NSWCCA 131.
"""


def test_sections_skip_toc_and_end_at_next_heading():
    secs = {s.number: s for s in sections(ACT)}
    assert list(secs) == ["1", "5B", "5C"]
    assert secs["5B"].heading == "General principles"
    lines = ACT.split("\n")
    assert lines[secs["5B"].line_start - 1].startswith("5B ")
    assert lines[secs["5B"].line_end - 1].strip() == "(2) In determining ..."
    toc = {s.number: s.line_start for s in sections(CTH_TOC)}
    assert CTH_TOC.split("\n")[toc["1"] - 1] == "1  Short title"


def test_section_numbers():
    assert section_numbers("5B(1)(a), 5C and 5D") == ["5B", "5C", "5D"]
    assert section_numbers("51.8, 51.9(1)") == ["51.8", "51.9"]


def test_extract_header_and_body():
    cases, legs = extract(DECISION)
    keys = [(c.para, c.field, c.key) for c in cases]
    assert (None, "cases", "71 NSWLR 61") in keys
    assert (None, "cases", "[2007] NSWCA 369") in keys
    assert (1, None, "[2019] NSWSC 131") in keys
    assert not any(c.key == "[2021] NSWCA 161" for c in cases)  # header, not a citation field
    got = {(g.para, g.field, g.title, g.section) for g in legs}
    assert (None, "legislation", "Conveyancing Act 1919", "66G") in got
    assert (None, "legislation", "Crimes Act 1900", "93GA") in got
    assert (None, "legislation", "Uniform Civil Procedure Rules 2005", None) in got
    assert (1, None, "Civil Procedure Act 2005", "56") in got
    assert (2, None, "Civil Liability Act 2002", "5B") in got
    assert (2, None, "Civil Liability Act 2002", "5D") in got
    assert not any(g.section == "5O" for g in legs)  # "the Act" is not defined here
    assert (3, None, "Fair Work Act 2009", "562") in got
    assert (3, None, "Fair Work Act 2009", "570") in got
    assert {g.section for g in legs if g.para == 4} == {"10"}
    pairs = {c.key: c.parallel for c in cases}
    assert pairs["71 NSWLR 61"] == "[2007] NSWCA 369"
    assert pairs["[2007] NSWCA 369"] == "71 NSWLR 61"
    assert pairs["20 NSWLR 114"] is None  # another case's citation follows, not a parallel one


def test_resolve_title_drops_leading_words():
    by_title = {title_key("Civil Liability Act 2002 (NSW)"): {"new_south_wales": "id"}}
    assert resolve_title("Pursuant to the Civil Liability Act 2002", by_title) == {
        "new_south_wales": "id"
    }
    assert title_key("Criminal Code 1995 (Cth)") == "criminal code act 1995"


def test_parse_and_score_answers():
    from legal_agent.data.oalc_tasks import parse_answer, score_answer

    text = "Reasoning, citing [2019] NSWCA 1.\n\n**ANSWER:** [2021] NSWCA 0099; [2021] NSWCA 157"
    assert parse_answer("citing", text) == ["[2021] NSWCA 99", "[2021] NSWCA 157"]
    assert parse_answer("resolve", text) == ["[2021] NSWCA 99"]
    assert parse_answer("section", "ANSWER: s 5B(1)") == ["5B"]
    assert parse_answer("section", "Answer: Section 7.26") == ["7.26"]
    assert parse_answer("section", "no answer line") == []
    got = score_answer("citing", text, ["[2021] NSWCA 157", "[2021] NSWCA 161"])
    assert got["exact"] == 0.0 and got["precision"] == 0.5 and got["recall"] == 0.5
    assert score_answer("section", "ANSWER: 5b", ["5B"])["exact"] == 1.0


def test_may_cite_loose_reading():
    from legal_agent.data.oalc_tasks import may_cite

    title = "Environmental Planning and Assessment Act 1979 (NSW)"
    text = (
        "# X\n---\n[1] Under the Environmental Planning and Assessment Act 1979 (NSW) "
        "(EPA Act) ...\n[2] The consent authority's duties (s 4.15(1)) apply."
    )
    assert may_cite(text, title, "4.15")
    assert not may_cite(text, title, "4.1")
    assert not may_cite(text.replace("EPA Act", "X").replace("Environmental", "Y"), title, "4.15")
    assert may_cite(
        "# X\n---\nAn order under s.28A(2) Criminal Appeal Act 1912.",
        "Criminal Appeal Act 1912 (NSW)",
        "28A",
    )
    assert may_cite("Receiving (s188 Crimes Act 1900)", "Crimes Act 1900 (NSW)", "188")
    assert (
        may_cite(
            "The AIA, including ss 15AA and 15AB.", "Acts Interpretation Act 1901 (Cth)", "15AB"
        )
        is False
    )
    assert may_cite(
        "Acts Interpretation Act 1901 (Cth), including ss 15AA and 15AB.",
        "Acts Interpretation Act 1901 (Cth)",
        "15AB",
    )
    assert may_cite(
        "contrary to s 307.5(1) of the Criminal Code (Cth)", "Criminal Code Act 1995 (Cth)", "307.5"
    )
    long_list = (
        "an offence under ss "
        + ", ".join(f"61K{c}" for c in "ABCDEFGHIJ")
        + ", 66DD or 80A of the Crimes Act"
    )
    assert may_cite(long_list, "Crimes Act 1900 (NSW)", "66DD")
