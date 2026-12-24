import pytest

from legal_agent.data import legal_rag_bench as data
from legal_agent.data.legal_rag_bench import load_passages, load_questions, record_to_sample
from legal_agent.evals import legal_rag_bench as tasks
from legal_agent.evals.legal_rag_bench import lrb_closed_book


def test_record_to_sample_maps_fields():
    s = record_to_sample(
        {"id": 7, "question": "Q?", "answer": "A.", "relevant_passage_id": "1.1-c1-s1"}
    )
    assert s.id == "7"
    assert s.input == "Q?"
    assert s.target == "A."
    assert s.metadata == {"relevant_passage_id": "1.1-c1-s1"}


@pytest.mark.integration
def test_questions_and_passages_load():
    questions = load_questions()
    passages = load_passages()
    assert len(questions) == 100
    assert len(passages) == 4876
    # Every gold passage ID resolves to a passage in the corpus.
    missing = [s.id for s in questions if s.metadata["relevant_passage_id"] not in passages]
    assert missing == []


@pytest.fixture
def mini_benchmark(monkeypatch, tmp_path):
    """Build real tasks and indexes without using the network or a developer's cache."""

    def load_dataset(repo, name, split):
        assert repo == data.HF_REPO and split == "test"
        if name == "corpus":
            return [dict(id="1-c1-s1", title="Juries", text="Sample text.", footnotes=None)]
        assert name == "qa"
        return [
            dict(id=i, question=f"Question {i}?", answer="Sample.", relevant_passage_id="1-c1-s1")
            for i in range(6)
        ]

    monkeypatch.setattr(data.datasets, "load_dataset", load_dataset)
    monkeypatch.setattr(
        tasks, "get_bm25_index", lambda: data.get_bm25_index(tmp_path / "bm25.sqlite")
    )
    load_passages.cache_clear()
    yield
    load_passages.cache_clear()


def test_limit(mini_benchmark):
    assert len(load_questions(limit=5)) == 5


def test_closed_book_task_builds(mini_benchmark):
    t = lrb_closed_book(limit=2)
    assert len(t.dataset) == 2
    assert t.metadata == {"track": "A", "config": "B0"}


def test_closed_book_task_has_two_judges(mini_benchmark):
    t = lrb_closed_book(limit=1)
    assert len(t.scorer) == 2
    assert set(t.model_roles) == {"second_grader"}


def test_bm25_rag_task_builds(mini_benchmark):
    from legal_agent.evals.legal_rag_bench import lrb_bm25_rag

    t = lrb_bm25_rag(k=3, limit=1)
    assert len(t.scorer) == 3
    assert t.metadata["config"] == "B1"


def test_agent_task_builds(mini_benchmark):
    from legal_agent.evals.legal_rag_bench import lrb_agent_search

    t = lrb_agent_search(limit=1)
    assert t.metadata["config"] == "A2"
    assert t.message_limit == 50
