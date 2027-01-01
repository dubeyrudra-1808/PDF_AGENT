"""Asks the real models. Runs daily, because Groq retires models, and the fallback hides the loss of the first."""

import os

import pytest

from pdf_agent.chat import MODELS, NOT_FOUND, check_citations, make_llm, stream_answer
from pdf_agent.document import Chunk

pytestmark = pytest.mark.skipif(not os.getenv("LIVE"), reason="set LIVE=1 and GROQ_API_KEY to call Groq")

EXCERPTS = [Chunk(4, "The board is chaired by Ada Park."), Chunk(9, "The budget is 3 million euros.")]


@pytest.mark.parametrize("model", MODELS)
def test_model_answers_with_a_citation_and_admits_gaps(model):
    llm = make_llm(os.environ["GROQ_API_KEY"], [model])
    answer = "".join(stream_answer(llm, "Who chairs the board?", EXCERPTS, []))
    assert "Ada Park" in " ".join(answer.split())  # the models also use U+202F as a space
    assert check_citations(answer, EXCERPTS) == ([4], [])
    assert NOT_FOUND in "".join(stream_answer(llm, "When was the company founded?", EXCERPTS, []))
