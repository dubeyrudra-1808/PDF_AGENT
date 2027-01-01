import numpy as np

from pdf_agent.document import Chunk
from pdf_agent.index import BM25, HybridIndex, fuse, tokenize


def test_identifiers_stay_whole():
    assert tokenize("NPR 7123.1, SP 800-207.") == ["npr", "7123.1", "sp", "800-207"]


def test_bm25_prefers_rare_terms_and_skips_documents_without_a_match():
    bm25 = BM25(["the risk plan", "the risk of orbital debris", "the budget"])
    assert bm25.rank("risk of debris", k=5) == [1, 0]
    assert bm25.rank("unrelated", k=5) == []


def test_bm25_normalizes_for_length():
    assert BM25(["debris " + "filler " * 50, "debris"]).rank("debris", k=2) == [1, 0]


def test_fusion_rewards_agreement_between_rankings():
    assert fuse([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_search_returns_the_matching_chunk_first(models):
    chunks = [Chunk(1, "satellites burn up"), Chunk(2, "the board approves changes"), Chunk(3, "costs grow late")]
    index = HybridIndex(chunks, *models)
    for mode in ("dense", "bm25", "hybrid", "reranked"):
        assert index.search("who approves changes?", k=2, mode=mode)[0].page == 2


def test_k_larger_than_the_document(models):
    assert len(HybridIndex([Chunk(1, "only chunk")], *models).search("chunk", k=5)) == 1


def test_query_without_keywords_falls_back_to_dense(models):
    assert HybridIndex([Chunk(1, "text")], *models).search("???", k=1) == [Chunk(1, "text")]


def test_reranker_has_the_last_word(models):
    class Reversed:
        def predict(self, pairs):
            return np.arange(len(pairs), dtype=float)

    index = HybridIndex([Chunk(1, "budget plan"), Chunk(2, "risk plan")], models[0], Reversed())
    assert index.search("risk plan", mode="hybrid")[0].page == 2
    assert index.search("risk plan")[0].page == 1
