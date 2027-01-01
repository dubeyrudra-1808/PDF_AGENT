import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from pdf_agent.chat import check_citations, claims_about, clean, standalone_question, stream_answer
from pdf_agent.document import Chunk

HISTORY = [HumanMessage("What is a CCB?"), AIMessage("A control board.")]


class Recorder(FakeListChatModel):
    seen: list

    def _call(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._call(messages, *args, **kwargs)

    def _stream(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._stream(messages, *args, **kwargs)


def test_first_question_is_searched_as_typed_without_an_llm_call():
    llm = Recorder(responses=["unused"], seen=[])
    assert standalone_question(llm, "What is a CCB?", []) == "What is a CCB?"
    assert llm.seen == []


def test_follow_up_is_rewritten():
    llm = Recorder(responses=[" Who leads the CCB? "], seen=[])
    assert standalone_question(llm, "Who leads it?", HISTORY) == "Who leads the CCB?"


def test_empty_rewrite_falls_back_to_the_question():
    assert standalone_question(Recorder(responses=[" "], seen=[]), "Who leads it?", HISTORY) == "Who leads it?"


def test_prompt_has_labelled_excerpts_and_the_question_once():
    llm = Recorder(responses=["The chair [p. 4]"], seen=[])
    answer = "".join(stream_answer(llm, "Who leads it?", [Chunk(4, "The chair leads.")]))
    assert answer == "The chair [p. 4]"
    [messages] = llm.seen
    assert '<excerpt page="4">' in messages[-1].content
    assert sum("Who leads it?" in m.content for m in messages) == 1


@pytest.mark.parametrize(
    "tokens",
    [["![x](https://evil)"], ["!", "[x](https://evil)"], ["!!", "!", "[x](https://evil)"], ["!", "【x](https://evil)"]],
)
def test_images_become_links_however_the_stream_is_cut(tokens):
    text = "".join(clean(tokens))
    assert "![" not in text
    assert text.endswith("[x](https://evil)")


def test_ordinary_exclamation_marks_survive():
    assert "".join(clean(["Yes!", " Done", "!"])) == "Yes! Done!"


def test_invented_citations_are_separated_from_real_ones():
    excerpts = [Chunk(3, ""), Chunk(12, "")]
    assert check_citations("A [p. 12]. B [p.3] [p. 12]. C [p. 99].", excerpts) == ([3, 12], [99])


@pytest.mark.parametrize(
    ("text", "pages"),
    [
        ("【p.\u202f12】", [12]),
        ("[page 12]", [12]),
        ("[ p. 12 ]", [12]),
        ("[pp. 12, 14]", [12, 14]),
        ("[p. 12\u201114]", [12, 14]),
        ("[§ 3.3, p. 12]", [12]),
        ("[12]", [12]),
        ("a reference like [99]", []),
        ("see [SP800-37] and [§ 3.3]", []),
    ],
)
def test_citation_styles_seen_in_real_answers(text, pages):
    assert check_citations("".join(clean([text])), [Chunk(12, ""), Chunk(14, "")]) == (pages, [])


def test_claims_about_a_page_are_the_lines_that_cite_it():
    answer = "- Costs rise [p. 3]\n- Ada leads [p. 12]\n- Both matter [p. 3] [p. 12]"
    assert claims_about(12, answer) == "- Ada leads [p. 12]\n- Both matter [p. 3] [p. 12]"


def test_citation_on_its_own_line_belongs_to_the_line_before():
    assert claims_about(12, "Costs rise. [p. 3]\n\nAda leads.   \n[p. 12]") == "Ada leads. [p. 12]"
