"""Streamlit UI."""

import logging
import os
import sys
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import APIError, AuthenticationError, RateLimitError
from langchain_core.messages import AIMessage, HumanMessage

import pdf_agent

# Streamlit Cloud pulls new code into the running process, which keeps every module that it has already imported.
# A new app.py then calls old functions, so drop the package when its files have changed.
if getattr(pdf_agent, "LOADED", None) is None or pdf_agent.version() != pdf_agent.LOADED:
    for name in [name for name in sys.modules if name.split(".")[0] == "pdf_agent"]:
        del sys.modules[name]
    st.cache_resource.clear()

from pdf_agent.chat import check_citations, claims_about, make_llm, standalone_question, stream_answer
from pdf_agent.document import PdfError, chunk_pages, extract_pages, render_page
from pdf_agent.index import HybridIndex, asks_for_overview, load_models, matching_sentences

SAMPLE = Path(__file__).parent / "samples/nist-ai-rmf.pdf"
SAMPLE_NAME = "NIST AI Risk Management Framework"
STARTERS = ["What is this document about?", "What are the key points?"]
SAMPLE_STARTERS = [*STARTERS, "Does NIST tell organizations how much risk is acceptable?"]
PALE, BRIGHT = "#fff6cc", "#ffdd57"
ISSUES = "https://github.com/dubeyrudra-1808/PDF_AGENT/issues"

logging.basicConfig(format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("pdf_agent")
log.setLevel(logging.INFO)


def shared_key() -> str | None:
    if key := os.getenv("GROQ_API_KEY"):
        return key
    try:
        return st.secrets["GROQ"]["API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


@st.cache_resource(show_spinner="Loading the search models…")
def models():
    return load_models()


# Scoped to the session, because the key may belong to the visitor.
@st.cache_resource(show_spinner=False, scope="session")
def groq_client(key: str):
    return make_llm(key)


# Cached by content, so two files with the same name can never share an index. Nothing is written to disk.
@st.cache_resource(max_entries=8, show_spinner="Reading and indexing the PDF…")
def build_index(data: bytes) -> HybridIndex:
    return HybridIndex(chunk_pages(extract_pages(data)), *models())


def open_document(name: str, data: bytes, starters: list[str]) -> None:
    try:
        build_index(data)
    except PdfError as e:
        log.info("rejected a PDF: %s", e)
        st.error(str(e))
        return
    st.session_state.update(name=name, data=data, starters=starters, turns=[])  # turns: (question, answer, excerpts)
    st.rerun()


def landing_page() -> None:
    upload = st.file_uploader("Choose a PDF", type="pdf")
    st.caption(
        "Your file stays in memory and is never saved. Groq gets the chat and the matching passages to write answers."
    )
    sample = st.button(f"No PDF at hand? Try the {SAMPLE_NAME}")
    if upload:
        open_document(upload.name, upload.getvalue(), STARTERS)
    elif sample:
        open_document(SAMPLE_NAME, SAMPLE.read_bytes(), SAMPLE_STARTERS)


@st.dialog("Source", width="large")
def show_page(page: int, answer: str, passages: list[str]) -> None:
    best = matching_sentences(claims_about(page, answer), passages)
    marks = [(text, PALE) for text in passages] + [(text, BRIGHT) for text in best]
    st.caption("The model read the pale text. The bright sentences match its answer best.")
    title = f"Page {page} of {st.session_state.name}"
    st.image(render_page(st.session_state.data, page, marks), caption=title, alt=title)


def show_answer(turn: int, question: str, answer: str, excerpts) -> None:
    st.markdown(answer)
    if asks_for_overview(question):
        st.caption(f"Based on {len(excerpts)} passages from across the document, not on every page.")
    cited, invented = check_citations(answer, excerpts)
    if invented:
        pages = ", ".join(map(str, invented))
        st.warning(f"The answer cites pages that it was not shown: {pages}. Do not rely on them.")
    with st.container(horizontal=True):
        for page in cited:
            if st.button(f"Show page {page}", key=f"page-{turn}-{page}"):
                show_page(page, answer, [c.text for c in excerpts if c.page == page])


def transcript() -> str:
    turns = [f"## {question}\n\n{answer}\n" for question, answer, _ in st.session_state.turns]
    return "\n".join([f"# {st.session_state.name}\n", *turns])


def reply(question: str, key: str) -> None:
    st.chat_message("user").markdown(question)
    turns = st.session_state.turns
    history = [m for q, a, _ in turns for m in (HumanMessage(q), AIMessage(a))]
    with st.chat_message("assistant"):
        try:
            llm = groq_client(key)
            start = time.perf_counter()
            standalone = standalone_question(llm, question, history)
            excerpts = build_index(st.session_state.data).select(standalone)
            found = time.perf_counter()
            answer = st.write_stream(stream_answer(llm, standalone, excerpts))
        except AuthenticationError:
            st.error("Groq did not accept this API key. Check it in the sidebar.")
        except RateLimitError:
            st.error("The Groq quota is used up for now. Wait a minute, or add your own free key in the sidebar.")
        except APIError as e:
            log.warning("groq failed: %s", e.message)
            st.error(f"Groq could not answer: {e.message}")
        else:
            # Times only. Questions, answers and documents are private.
            log.info("answered: search %.2fs, model %.2fs", found - start, time.perf_counter() - found)
            turns.append((question, answer, excerpts))
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="PDF Agent", page_icon="📄", menu_items={"Report a bug": ISSUES})
    load_dotenv()
    st.title("PDF Agent")
    st.caption("Ask a PDF anything. Every answer links to the passage it came from.")

    with st.sidebar:
        own_key = st.text_input("Your Groq API key (optional)", type="password", help="Used for this session only.")
        st.caption("Visitors share a small quota. A [free key](https://console.groq.com/keys) gives you your own.")
    key = own_key.strip() or shared_key()

    if "data" not in st.session_state:
        landing_page()
        return

    with st.sidebar:
        st.divider()
        st.text(st.session_state.name)
        if st.button("Open another PDF"):
            del st.session_state.data
            st.rerun()
        if st.session_state.turns:
            if st.button("Clear conversation"):
                st.session_state.turns = []
                st.rerun()
            st.download_button("Download conversation", transcript(), "conversation.md", "text/markdown")

    for n, (question, answer, excerpts) in enumerate(st.session_state.turns):
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            show_answer(n, question, answer, excerpts)

    question = st.chat_input("Ask about this document", disabled=not key)
    if not key:
        st.info("Add a Groq API key in the sidebar to start asking.")
        return
    if not st.session_state.turns:
        question = st.pills("Start with one of these", st.session_state.starters) or question
    if question:
        reply(question, key)


main()
