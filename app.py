"""Streamlit UI."""

import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import APIError, RateLimitError
from langchain_core.messages import AIMessage, HumanMessage

from pdf_agent.chat import check_citations, make_llm, standalone_question, stream_answer
from pdf_agent.document import PdfError, chunk_pages, extract_pages
from pdf_agent.index import HybridIndex, load_models

SAMPLE = Path(__file__).parent / "samples/nist-ai-rmf.pdf"
SAMPLE_QUESTIONS = [
    "What makes an AI system trustworthy?",
    "Does NIST tell organizations how much risk is acceptable?",
    "What is the difference between security and resilience?",
]


def api_key() -> str | None:
    if key := os.getenv("GROQ_API_KEY"):
        return key
    try:
        return st.secrets["GROQ"]["API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


@st.cache_resource(show_spinner="Loading the search models…")
def models():
    return load_models()


@st.cache_resource(show_spinner=False)
def groq_client(key: str):
    return make_llm(key)  # one client for all questions, so that only the first pays for the connection


# Cached by content, so two files with the same name can never share an index. Nothing is written to disk.
@st.cache_resource(max_entries=8, show_spinner="Reading and indexing the PDF…")
def build_index(data: bytes) -> HybridIndex:
    return HybridIndex(chunk_pages(extract_pages(data)), *models())


def show_sources(answer: str, excerpts) -> None:
    cited, invented = check_citations(answer, excerpts)
    if invented:
        st.warning(
            f"The answer cites pages that it was not shown: {', '.join(map(str, invented))}. Do not rely on them."
        )
    pages = ", ".join(map(str, cited)) or "none"
    with st.expander(f"Sources: {len(excerpts)} excerpts. Cited pages: {pages}"):
        for chunk in excerpts:
            st.markdown(f"**Page {chunk.page}**{' (cited)' if chunk.page in cited else ''}")
            st.text(chunk.text)


st.set_page_config(page_title="PDF Agent", page_icon="📄")
load_dotenv()
st.title("PDF Agent")
st.caption("Ask a PDF anything. Every answer cites its pages, and says so when the document has no answer.")

key = api_key()
if not key:
    st.error("No Groq API key. Set `GROQ_API_KEY`, or `API_KEY` under `[GROQ]` in the Streamlit secrets.")
    st.stop()

with st.sidebar:
    upload = st.file_uploader("Your PDF", type="pdf")
    st.caption("Your file stays in memory. The excerpts that match a question are sent to Groq to write the answer.")
    use_sample = st.toggle("Use the sample: NIST AI Risk Management Framework", disabled=upload is not None)
    clear = st.button("Clear conversation")

if upload:
    data = upload.getvalue()
elif use_sample:
    data = SAMPLE.read_bytes()
else:
    st.info("Upload a PDF, or turn on the sample document in the sidebar.")
    st.stop()

try:
    index = build_index(data)
except PdfError as e:
    st.error(str(e))
    st.stop()

document = hashlib.sha256(data).hexdigest()
if clear or st.session_state.get("document") != document:
    st.session_state.document = document
    st.session_state.turns = []  # (question, answer, excerpts)

for question, answer, excerpts in st.session_state.turns:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        st.markdown(answer)
        show_sources(answer, excerpts)

question = st.chat_input("Ask about this document")
if use_sample and not upload and not st.session_state.turns:
    question = st.pills("Try one of these", SAMPLE_QUESTIONS) or question

if question:
    st.chat_message("user").markdown(question)
    history = [m for q, a, _ in st.session_state.turns for m in (HumanMessage(q), AIMessage(a))]
    llm = groq_client(key)
    with st.chat_message("assistant"):
        try:
            excerpts = index.search(standalone_question(llm, question, history))
            answer = st.write_stream(stream_answer(llm, question, excerpts, history))
        except RateLimitError:
            st.error("The free Groq quota is used up for now. Try again in a minute.")
            st.stop()
        except APIError as e:
            st.error(f"Groq could not answer: {e.message}")
            st.stop()
    st.session_state.turns.append((question, answer, excerpts))
    st.rerun()
