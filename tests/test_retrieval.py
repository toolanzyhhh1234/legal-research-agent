import math

from legal_agent.retrieval.bm25 import BM25Index, query_terms, to_fts_query
from legal_agent.retrieval.metrics import (
    first_relevant_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_query_terms_drop_stopwords_and_punctuation():
    assert query_terms('Is the judge "required" to excuse Bob? (s 32)') == [
        "judge",
        "required",
        "excuse",
        "bob",
        "32",
    ]


def test_fts_query_quotes_terms_so_operators_are_literal():
    assert to_fts_query("NOT guilty AND near") == '"guilty" OR "near"'
    assert to_fts_query("the of and") is None


def test_index_ranks_matching_passage_first(tmp_path):
    index = BM25Index.build(
        tmp_path / "t.sqlite",
        [
            ("a", "Excusing jurors", "The court may excuse a juror who cannot be impartial."),
            ("b", "Sentencing", "Standard sentences apply to murder."),
        ],
    )
    hits = index.search("when are jurors excused", k=5)
    assert [h.id for h in hits] == ["a"]  # stemming: excused -> excus, jurors -> juror
    assert len(index) == 2


def test_metrics():
    ranked = ["x", "gold", "y"]
    assert first_relevant_rank(ranked, {"gold"}) == 2
    assert recall_at_k(ranked, {"gold"}, 1) == 0.0
    assert recall_at_k(ranked, {"gold"}, 2) == 1.0
    assert reciprocal_rank(ranked, {"gold"}) == 0.5
    assert reciprocal_rank(ranked, {"gold"}, k=1) == 0.0
    assert math.isclose(ndcg_at_k(ranked, {"gold"}, 10), 1 / math.log2(3))
    assert ndcg_at_k(ranked, {"missing"}, 10) == 0.0
