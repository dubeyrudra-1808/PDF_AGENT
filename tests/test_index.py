import numpy as np
import pytest

from pdf_agent.document import Chunk
from pdf_agent.index import BM25, HybridIndex, asks_for_overview, fuse, matching_sentences, tokenize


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


@pytest.mark.parametrize(
    "question",
    [
        "Summarize this",
        "tl;dr",
        "What is this document about?",
        "What's in this file?",
        "Give me the gist",
        "summarise the pdf in 5 bullet points",
        "Can you explain this report in simple terms?",
        "What are the main takeaways?",
    ],
)
def test_questions_about_the_whole_document(question):
    assert asks_for_overview(question)


@pytest.mark.parametrize(
    "question",
    [
        "Summarize the section on risk tolerance",
        "What are the key points of the GOVERN function?",
        "What is zero trust about?",
        "What is the purpose of the policy engine?",
    ],
)
def test_questions_about_a_part_go_to_search(question):
    assert not asks_for_overview(question)


def test_overview_covers_the_whole_document_in_order(models):
    index = HybridIndex([Chunk(n, f"topic{n}") for n in range(1, 101)], *models)
    pages = [chunk.page for chunk in index.select("Summarize this")]
    assert pages == sorted(set(pages))
    assert pages[0] == 1
    assert pages[-1] > 80


def test_overview_of_a_single_chunk(models):
    assert HybridIndex([Chunk(1, "all of it")], *models).select("Summarize this") == [Chunk(1, "all of it")]


def test_matching_sentences_come_from_overlapping_passages_once():
    passages = ["Costs rise late. The board is chaired by Ada.", "chaired by Ada. Meetings are weekly."]
    assert matching_sentences("Ada chairs the board", passages, k=2) == ["The board is chaired by Ada."]
