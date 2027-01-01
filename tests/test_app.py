import sys

import httpx
import pytest
import streamlit as st
from conftest import WordEmbedder, WordReranker, make_pdf
from groq import AuthenticationError, RateLimitError
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import pdf_agent.chat
import pdf_agent.index

KEYS = []


@pytest.fixture
def app(monkeypatch):
    st.cache_resource.clear()
    KEYS.clear()
    monkeypatch.setenv("GROQ_API_KEY", "shared")
    monkeypatch.setattr(pdf_agent.index, "load_models", lambda: (WordEmbedder(), WordReranker()))
    use_model(monkeypatch, FakeListChatModel(responses=["It is alpha [p. 1]. It is free [p. 999]."]))
    return AppTest.from_file("../app.py", default_timeout=60).run()


def use_model(monkeypatch, model):
    def make_llm(key):
        KEYS.append(key)
        return model

    monkeypatch.setattr(pdf_agent.chat, "make_llm", make_llm)


def failing_model(error, status):
    class Failing(FakeListChatModel):
        def _stream(self, *args, **kwargs):
            response = httpx.Response(status, request=httpx.Request("POST", "https://groq"))
            raise error("no", response=response, body=None)

    return Failing(responses=[""])


def button(app, label):
    return next(b for b in app.button if b.label.startswith(label))


def upload(app, *pages):
    app.file_uploader[0].upload("report.pdf", make_pdf(*pages), "application/pdf")
    return app.run()


def ask(app, question):
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return app


def test_sample_opens_without_an_upload(app):
    button(app, "No PDF at hand?").click().run()
    assert "NIST" in app.sidebar.text[0].value
    assert app.chat_input


def test_citations_open_the_page_and_invented_ones_are_flagged(app):
    ask(upload(app, "alpha document"), "alpha?")
    assert "999" in app.warning[0].value
    assert [b.label for b in app.button if b.label.startswith("Show page")] == ["Show page 1"]
    button(app, "Show page 1").click().run()
    assert not app.exception


def test_same_file_name_with_other_content_gets_its_own_index_and_chat(app):
    ask(upload(app, "alpha document"), "alpha?")
    assert app.session_state.turns[0][2][0].text == "alpha document"
    button(app, "Open another PDF").click().run()
    upload(app, "beta document")
    assert not app.chat_message
    assert ask(app, "beta?").session_state.turns[0][2][0].text == "beta document"


def test_summary_says_that_it_is_based_on_samples(app):
    ask(upload(app, "alpha", "beta"), "Summarize this")
    assert any("2 passages" in c.value for c in app.caption)


def test_clear_conversation_keeps_the_document(app):
    ask(upload(app, "alpha document"), "alpha?")
    button(app, "Clear conversation").click().run()
    assert not app.chat_message
    assert app.chat_input


def test_scan_is_explained_and_another_file_can_be_chosen(app):
    upload(app, "")
    assert "OCR" in app.error[0].value
    assert app.file_uploader


def test_own_key_replaces_the_shared_one(app):
    app.sidebar.text_input[0].set_value(" mine ").run()
    ask(upload(app, "alpha document"), "alpha?")
    assert KEYS == ["mine"]


def test_without_any_key_the_visitor_is_asked_for_one(app, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    upload(app, "alpha document")
    assert app.chat_input[0].disabled
    assert "sidebar" in app.info[0].value


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [(RateLimitError, 429, "own free key"), (AuthenticationError, 401, "did not accept")],
)
def test_groq_errors_are_explained(app, monkeypatch, error, status, message):
    use_model(monkeypatch, failing_model(error, status))
    ask(upload(app, "alpha document"), "alpha?")
    assert message in app.error[0].value
    assert app.session_state.turns == []


@pytest.mark.parametrize("loaded", [None, 1])
def test_deploy_into_a_running_process_reloads_the_package(app, monkeypatch, loaded):
    before = {name: module for name, module in sys.modules.items() if name.split(".")[0] == "pdf_agent"}
    monkeypatch.setattr(pdf_agent, "LOADED", loaded)
    try:
        app.run()
        assert not app.exception
        assert sys.modules["pdf_agent.chat"] is not before["pdf_agent.chat"]
        reloaded = sys.modules["pdf_agent.chat"]
        app.run()
        assert sys.modules["pdf_agent.chat"] is reloaded
    finally:
        sys.modules.update(before)  # the other tests patch these
