import httpx
import pytest
from conftest import WordEmbedder, WordReranker, make_pdf
from groq import RateLimitError
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import pdf_agent.chat
import pdf_agent.index


@pytest.fixture
def app(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(pdf_agent.index, "load_models", lambda: (WordEmbedder(), WordReranker()))
    set_answer(monkeypatch, "It is voluntary [p. 7]. It is free [p. 999].")
    return AppTest.from_file("../app.py", default_timeout=60)


def set_answer(monkeypatch, answer):
    monkeypatch.setattr(pdf_agent.chat, "make_llm", lambda key: FakeListChatModel(responses=[answer]))


def upload(app, *pages):
    app.sidebar.file_uploader[0].upload("report.pdf", make_pdf(*pages), "application/pdf")
    return app.run()


def test_missing_key_is_explained(app, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert "No Groq API key" in app.run().error[0].value


def test_answer_shows_sources_and_flags_invented_citations(app):
    app.run().sidebar.toggle[0].set_value(True).run()
    app.chat_input[0].set_value("Is the framework voluntary for organizations?").run()
    assert not app.exception
    assert "voluntary" in app.chat_message[1].markdown[0].value
    assert "999" in app.warning[0].value
    assert app.expander[0].label == "Sources: 5 excerpts. Cited pages: 7"


def test_same_file_name_with_other_content_gets_its_own_index_and_chat(app):
    upload(app.run(), "alpha document")
    app.chat_input[0].set_value("alpha?").run()
    assert app.text[0].value == "alpha document"
    upload(app, "beta document")
    assert not app.chat_message
    app.chat_input[0].set_value("beta?").run()
    assert app.text[0].value == "beta document"


def test_scan_is_explained(app):
    assert "OCR" in upload(app.run(), "").error[0].value


def test_rate_limit_is_explained(app, monkeypatch):
    class Limited(FakeListChatModel):
        def _stream(self, *args, **kwargs):
            response = httpx.Response(429, request=httpx.Request("POST", "https://groq"))
            raise RateLimitError("slow down", response=response, body=None)

    monkeypatch.setattr(pdf_agent.chat, "make_llm", lambda key: Limited(responses=[""]))
    upload(app.run(), "text")
    app.chat_input[0].set_value("anything?").run()
    assert "quota" in app.error[0].value
    assert not app.exception
