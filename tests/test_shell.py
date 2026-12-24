from legal_agent.data.legal_rag_bench import Passage, _natural_key, passage_markdown, passage_path
from legal_agent.evals.agent import content_lines, mentions_id
from legal_agent.tools.shell import format_result, truncate_output


def test_passage_path_nests_by_part_and_section():
    assert passage_path("1.2-c2-s2") == "1/1.2/1.2-c2-s2.md"
    assert passage_path("7.3.9.1-c5-s1") == "7/7.3.9.1/7.3.9.1-c5-s1.md"
    assert passage_path("11-c1-s1") == "11/11/11-c1-s1.md"


def test_passage_markdown_has_id_heading_and_footnotes():
    md = passage_markdown(Passage("1.2-c2-s2", "1.2 Excusing Jurors", "Body.", "[^1]: Note."))
    assert md.startswith("# [1.2-c2-s2] 1.2 Excusing Jurors\n\nBody.")
    assert "## Footnotes\n\n[^1]: Note." in md
    assert "Footnotes" not in passage_markdown(Passage("x-c1-s1", "T", "Body.", ""))


def test_natural_sort():
    ids = ["1.10-c1-s1", "1.2-c2-s10", "1.2-c2-s9"]
    assert sorted(ids, key=_natural_key) == ["1.2-c2-s9", "1.2-c2-s10", "1.10-c1-s1"]


def test_truncate_output_keeps_head_and_explains():
    short = "a\nb\n"
    assert truncate_output(short, 100) == short
    long = "".join(f"line {i}\n" for i in range(1000))
    out = truncate_output(long, 100)
    assert out.startswith("line 0\n")
    assert "[Output truncated: showing the first" in out
    assert f"of {len(long):,} characters" in out
    assert out.split("\n[Output")[0].endswith("line 12")  # cut at a line end


def test_format_result():
    assert format_result("", "", 1) == "(no output, exit code 1)"
    assert format_result("out\n", "", 0) == "out\n"
    assert format_result("out\n", "err\n", 2) == "err\n\nout\n"


def test_mentions_id_matches_whole_ids_only():
    assert mentions_id("./1/1.2/1.2-c2-s2.md:3:text", "1.2-c2-s2")
    assert mentions_id("see [1.2-c2-s2].", "1.2-c2-s2")
    assert not mentions_id("1/1.2/1.2-c2-s20.md", "1.2-c2-s2")
    assert not mentions_id("11/11.2/11.2-c2-s2.md", "1.2-c2-s2")
    assert not mentions_id("1/1.1.2/1.1.2-c2-s2.md", "1.2-c2-s2")


def test_content_lines():
    assert content_lines("short\n" + "x" * 25 + "\n") == ["x" * 25]
    assert content_lines("tiny") == ["tiny"]


def test_bash_instructions_a1_unchanged_a3_adds_search():
    from legal_agent.evals.agent import SEARCH_COMMAND_NOTE, bash_instructions

    a1, a3 = bash_instructions("X"), bash_instructions("X", search_command=True)
    assert "search command" not in a1
    assert "there is no network. Use the shell to research" in a1
    assert SEARCH_COMMAND_NOTE in a3
    assert a3.replace("\n\n" + SEARCH_COMMAND_NOTE + "\n\n", " ") == a1


def test_search_cli_prints_file_paths(tmp_path):
    from legal_agent.retrieval.bm25 import BM25Index
    from legal_agent.tools.search_cli import format_hits, main

    path = tmp_path / "idx.sqlite"
    BM25Index.build(path, [("1.2-c2-s2", "Excusing Jurors", "The court may excuse a juror.")])
    index = BM25Index(path, read_only=True)
    out = format_hits(index, "excuse juror")
    assert "1. 1/1.2/1.2-c2-s2.md  Excusing Jurors" in out
    assert "No passages match" in format_hits(index, "the of")
    assert main(["--index", str(path), "-k", "50", "juror"]) == 0
