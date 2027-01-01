"""Measure retrieval and answers against questions.jsonl.

python -m evals.run retrieval                 # no API key needed
python -m evals.run retrieval --doc ai-rmf --min-hit5 0.75   # the CI gate
python -m evals.run followups                 # needs GROQ_API_KEY
python -m evals.run answers                   # needs GROQ_API_KEY, slow on the free tier
python -m evals.run grade                     # grades the saved answers again
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from dotenv import load_dotenv
from groq import RateLimitError
from langchain_core.messages import AIMessage, HumanMessage

from pdf_agent.chat import (
    MODELS,
    NOT_FOUND,
    check_citations,
    claims_about,
    make_llm,
    standalone_question,
    stream_answer,
)
from pdf_agent.document import CHUNK_OVERLAP, CHUNK_SIZE, Chunk, chunk_pages, extract_pages
from pdf_agent.index import EMBED_MODEL, HybridIndex, load_models, matching_sentences

HERE = Path(__file__).parent
# Public-domain documents of the US government. The hash fails the run if a publisher replaces a file.
DOCS = {
    "ai-rmf": (HERE.parent / "samples/nist-ai-rmf.pdf", None, None),
    "zero-trust": (
        HERE / ".cache/zero-trust.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
        "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    ),
    "nasa-se": (
        HERE / ".cache/nasa-se.pdf",
        "https://www.nasa.gov/wp-content/uploads/2018/09/nasa_systems_engineering_handbook_0.pdf",
        "8eeb4887a4dc57a23049da7dd2ed556833cf98e214b240468d987873164ff688",
    ),
}


def read_document(name: str) -> bytes:
    path, url, sha256 = DOCS[name]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(request, timeout=120).read())
    data = path.read_bytes()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        sys.exit(f"{path} does not match the pinned hash")
    return data


def read_questions(file: str, docs: list[str]) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / file).read_text("utf-8").splitlines()]
    return [row for row in rows if row["doc"] in docs]


class CachedEmbedder:
    """Keeps document vectors on disk, so that only the first run pays for embedding."""

    def __init__(self, model):
        self.model = model

    def encode(self, texts, **kwargs):
        if len(texts) == 1:  # a query, whose latency is measured
            return self.model.encode(texts, **kwargs)
        key = hashlib.sha256("\0".join([EMBED_MODEL, *texts]).encode()).hexdigest()[:16]
        path = HERE / f".cache/{key}.npy"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            np.save(path, self.model.encode(texts, **kwargs))
        return np.load(path)


def build_indexes(docs: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> dict[str, HybridIndex]:
    embedder, reranker = load_models()
    embedder = CachedEmbedder(embedder)
    indexes = {}
    for doc in docs:
        pages = extract_pages(read_document(doc))
        start = time.perf_counter()
        indexes[doc] = HybridIndex(chunk_pages(pages, size, overlap), embedder, reranker)
        seconds = time.perf_counter() - start
        print(f"{doc}: {len(pages)} pages, {len(indexes[doc].chunks)} chunks, indexed in {seconds:.1f}s", flush=True)
    return indexes


def holds(text: str, evidence: str) -> bool:
    return " ".join(evidence.split()) in " ".join(text.split())


def first_hit(chunks, evidence: str) -> int | None:
    """Rank of the first chunk that contains the evidence sentence itself, not only the right page."""
    return next((rank for rank, c in enumerate(chunks, 1) if holds(c.text, evidence)), None)


def summarize(ranks: list[int | None]) -> str:
    hits = " | ".join(f"{sum(r is not None and r <= k for r in ranks)}/{len(ranks)}" for k in (1, 3, 5))
    return f"{hits} | {sum(1 / r for r in ranks if r) / len(ranks):.2f}"


def retrieval(docs: list[str], min_hit5: float, size: int, overlap: int) -> None:
    indexes = build_indexes(docs, size, overlap)
    questions = [q for q in read_questions("questions.jsonl", docs) if q["evidence"]]
    for q in questions:
        if not any(holds(c.text, q["evidence"]) for c in indexes[q["doc"]].chunks):
            print(f"Always a miss, because no chunk holds the whole evidence: {q['question']}")

    print("\n| mode | document | hit@1 | hit@3 | hit@5 | MRR@10 | p50 search |\n|---|---|---|---|---|---|---|")
    for mode in ("dense", "bm25", "hybrid", "reranked"):
        ranks, times = {doc: [] for doc in docs}, []
        for q in questions:
            start = time.perf_counter()
            found = indexes[q["doc"]].search(q["question"], k=10, mode=mode)
            times.append(time.perf_counter() - start)
            ranks[q["doc"]].append(first_hit(found, q["evidence"]))
        everything = [r for doc in docs for r in ranks[doc]]
        for doc in docs:
            print(f"| {mode} | {doc} | {summarize(ranks[doc])} | |")
        print(f"| **{mode}** | **all** | {summarize(everything)} | {median(times) * 1000:.0f} ms |")

    hit5 = sum(r is not None and r <= 5 for r in everything) / len(everything)
    if hit5 < min_hit5:
        sys.exit(f"hit@5 is {hit5:.2f}, below the required {min_hit5}")


def patiently(call, *args):
    """Wait out rate limits. The time spent waiting is not part of any reported latency."""
    while True:
        try:
            return call(*args)
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", 20))
            if wait > 120:
                sys.exit(f"Daily quota is used up: {e}")
            time.sleep(wait + 1)


def followups(docs: list[str]) -> None:
    indexes = build_indexes(docs)
    llm = make_llm(os.environ["GROQ_API_KEY"])
    raw, rewritten = [], []
    for q in read_questions("followups.jsonl", docs):
        history = [HumanMessage(q["history"][0]), AIMessage(q["history"][1])]
        query = patiently(standalone_question, llm, q["question"], history)
        index = indexes[q["doc"]]
        raw.append(first_hit(index.search(q["question"], k=10), q["evidence"]))
        rewritten.append(first_hit(index.search(query, k=10), q["evidence"]))
        print(f"{raw[-1]} -> {rewritten[-1]}: {q['question']} -> {query}", flush=True)
    print("\n| query | hit@1 | hit@3 | hit@5 | MRR@10 |\n|---|---|---|---|---|")
    print(f"| as typed | {summarize(raw)} |\n| rewritten | {summarize(rewritten)} |")


def results_file(model: str) -> Path:
    return HERE / "results" / f"{model.split('/')[-1]}.jsonl"


def answers(docs: list[str], limit: int | None) -> None:
    indexes = build_indexes(docs)
    questions = read_questions("questions.jsonl", docs)[:: max(1, 60 // limit) if limit else 1]
    excerpts = [indexes[q["doc"]].select(q["question"]) for q in questions]

    def ask(llm, question: str, chunks: list[Chunk]) -> dict:
        text, first = "", None
        start = time.perf_counter()
        for token in stream_answer(llm, question, chunks, []):
            if token and first is None:
                first = time.perf_counter() - start
            text += token
        return {"answer": text, "first_s": first, "total_s": time.perf_counter() - start}

    def run(model: str) -> None:
        llm = make_llm(os.environ["GROQ_API_KEY"], [model])
        results_file(model).parent.mkdir(exist_ok=True)
        with results_file(model).open("w", encoding="utf-8") as f:
            for q, chunks in zip(questions, excerpts, strict=True):
                f.write(json.dumps({**q, **patiently(ask, llm, q["question"], chunks)}, ensure_ascii=False) + "\n")
                f.flush()

    with ThreadPoolExecutor() as pool:  # rate limits are per model, so the models do not slow each other down
        list(pool.map(run, MODELS))
    grade(docs, indexes)


def grade(docs: list[str], indexes: dict[str, HybridIndex] | None = None) -> None:
    """Grade the saved answers. Changing how answers are graded does not need new ones."""
    indexes = indexes or build_indexes(docs)
    questions = {q["question"]: q for q in read_questions("questions.jsonl", docs)}
    excerpts = {}
    print(
        "\n| model | correct | cites the evidence page | highlights the evidence | refuses unanswerable "
        "| wrongly refuses | invented citations | p50 first token | p50 / p95 full answer |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    for model in MODELS:
        rows = [json.loads(line) for line in results_file(model).read_text("utf-8").splitlines()]
        rows = [{**row, **questions[row["question"]]} for row in rows if row["question"] in questions]
        for row in rows:
            index, question = indexes[row["doc"]], row["question"]
            if question not in excerpts:
                excerpts[question] = index.select(question)
            grade_one(row, index, excerpts[question])
        results_file(model).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")

        known = [r for r in rows if r["evidence"]]
        unknown = [r for r in rows if not r["evidence"]]
        times = sorted(r["total_s"] for r in rows)
        print(
            f"| {model} | {sum(r['correct'] for r in known)}/{len(known)} "
            f"| {sum(r['cites_evidence'] for r in known)}/{len(known)} "
            f"| {sum(r['highlights_evidence'] for r in known)}/{len(known)} "
            f"| {sum(r['refused'] for r in unknown)}/{len(unknown)} "
            f"| {sum(r['refused'] for r in known)}/{len(known)} "
            f"| {sum(len(r['invented']) for r in rows)} "
            f"| {median(r['first_s'] for r in rows):.2f} s "
            f"| {median(times):.2f} s / {times[int(0.95 * len(times))]:.2f} s |"
        )


def grade_one(row: dict, index: HybridIndex, excerpts: list[Chunk]) -> None:
    text, evidence = row["answer"], row["evidence"]
    row["cited"], row["invented"] = check_citations(text, excerpts)
    row["refused"] = NOT_FOUND in text
    if not evidence:
        return
    row["retrieved"] = first_hit(excerpts, evidence) is not None
    row["correct"] = not row["refused"] and all(re.search(e, text, re.IGNORECASE) for e in row["expect"])
    pages = {c.page for c in index.chunks if holds(c.text, evidence)} & set(row["cited"])
    row["cites_evidence"] = bool(pages)
    bright = [
        sentence
        for page in pages
        for sentence in matching_sentences(claims_about(page, text), [c.text for c in excerpts if c.page == page])
    ]
    # The stored evidence is a part of a sentence, or runs over the end of one.
    row["highlights_evidence"] = any(holds(b, evidence) or holds(evidence, b) for b in bright)


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=["retrieval", "followups", "answers", "grade"])
    parser.add_argument("--doc", action="append", choices=DOCS, help="only this document (repeatable)")
    parser.add_argument("--min-hit5", type=float, default=0, help="fail if hit@5 is lower")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="retrieval only")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP, help="retrieval only")
    parser.add_argument("--limit", type=int, help="ask about this many questions, spread over the set")
    args = parser.parse_args()
    chosen = args.doc or list(DOCS)
    if args.suite == "retrieval":
        retrieval(chosen, args.min_hit5, args.chunk_size, args.chunk_overlap)
    elif args.suite == "followups":
        followups(chosen)
    elif args.suite == "answers":
        answers(chosen, args.limit)
    else:
        grade(chosen)
