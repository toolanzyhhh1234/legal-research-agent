import pytest

from legal_agent.retrieval.bm25 import BM25Index
from legal_agent.tools.corpus import Doc, PassageCorpus


@pytest.fixture
def corpus(tmp_path):
    docs = [
        Doc("a-1", "Excusing jurors", "The court may excuse a juror who cannot be impartial."),
        Doc(
            "a-2",
            "Excusing jurors",
            "Challenges for cause are decided by the judge.",
            "[^1]: Ibid.",
        ),
        Doc("b-1", "Sentencing", "Standard sentences apply to murder."),
    ]
    index = BM25Index.build(tmp_path / "i.sqlite", [(d.id, d.title, d.text) for d in docs])
    return PassageCorpus("test", docs, index)


def test_search_lists_ids_titles_and_highlighted_excerpts(corpus):
    out = corpus.search("excuse an impartial juror", k=5)
    assert out.splitlines()[1].startswith("1. [a-1] Excusing jurors")
    assert "**" in out


def test_search_reports_no_match(corpus):
    assert corpus.search("zebra").startswith("No passages match")


def test_read_shows_text_footnotes_and_neighbours(corpus):
    out = corpus.read("[a-2]")
    assert out.startswith("[a-2] Excusing jurors")
    assert "Footnotes:\n[^1]: Ibid." in out
    assert out.endswith("Previous passage: a-1 | Next passage: b-1")


def test_read_unknown_id_raises(corpus):
    with pytest.raises(ValueError, match="No passage with ID"):
        corpus.read("zzz")


def test_drop_unanswered_tool_calls():
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser
    from inspect_ai.tool import ToolCall

    from legal_agent.evals.agent import drop_unanswered_tool_calls

    call = lambda i: ToolCall(id=i, function="search", arguments={"query": "x"})  # noqa: E731
    msgs = [
        ChatMessageUser(content="q"),
        ChatMessageAssistant(content="", tool_calls=[call("1"), call("2")]),
        ChatMessageTool(content="r1", tool_call_id="1", function="search"),
        ChatMessageTool(content="r2", tool_call_id="2", function="search"),
        ChatMessageAssistant(content="thinking", tool_calls=[call("3"), call("4")]),
        ChatMessageTool(content="r3", tool_call_id="3", function="search"),
        ChatMessageAssistant(content="", tool_calls=[call("5")]),
    ]
    out = drop_unanswered_tool_calls(msgs)
    assert len(out) == 6  # last message (only unanswered calls, no text) dropped
    assert [tc.id for tc in out[4].tool_calls] == ["3"]  # call 4 removed
    assert out[4].text == "thinking"
