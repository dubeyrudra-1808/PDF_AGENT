"""In-memory search: dense vectors (FAISS) and keywords (BM25), fused by rank, then reranked."""

import re
from collections import Counter, defaultdict
from typing import Literal

import faiss
import numpy as np

from pdf_agent.document import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CANDIDATES = 30  # how deep each ranking is read before fusion
RERANKED = 10  # 20 finds one more answer in 48, for twice the CPU time
RRF_K = 60  # the constant from Cormack et al. 2009; not tuned here

Mode = Literal["dense", "bm25", "hybrid", "reranked"]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([c.total() for c in counts], dtype=float)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))

        postings = defaultdict(list)
        for doc, count in enumerate(counts):
            for term, tf in count.items():
                postings[term].append((doc, tf))

        self.size = len(texts)
        self.weights = {}
        for term, entries in postings.items():
            docs, tf = np.array(entries).T
            idf = np.log(1 + (self.size - len(docs) + 0.5) / (len(docs) + 0.5))
            self.weights[term] = docs, idf * tf * (k1 + 1) / (tf + norm[docs])

    def rank(self, query: str, k: int) -> list[int]:
        scores = np.zeros(self.size)
        for term in set(tokenize(query)):
            if term in self.weights:
                docs, weight = self.weights[term]
                scores[docs] += weight
        return [int(i) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder, reranker):
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker
        texts = [c.text for c in chunks]
        vectors = self._embed(texts)
        # Exact search: at the few thousand chunks a PDF yields, an approximate index only loses recall.
        self.vectors = faiss.IndexFlatIP(vectors.shape[1])
        self.vectors.add(vectors)
        self.bm25 = BM25(texts)

    def search(self, query: str, k: int = 5, mode: Mode = "reranked") -> list[Chunk]:
        """The modes other than the default exist for the evals. Reranking returns at most RERANKED chunks."""
        rankings = []
        if mode != "bm25":
            _, ids = self.vectors.search(self._embed([query]), min(CANDIDATES, len(self.chunks)))
            rankings.append(ids[0].tolist())
        if mode != "dense":
            rankings.append(self.bm25.rank(query, CANDIDATES))
        found = [self.chunks[i] for i in fuse(rankings)]
        if mode == "reranked":
            found = found[:RERANKED]
            scores = self.reranker.predict([(query, chunk.text) for chunk in found])
            found = [found[i] for i in np.argsort(-scores, kind="stable")]
        return found[:k]

    def _embed(self, texts: list[str]) -> np.ndarray:
        # Unit vectors, so that the inner product is the cosine similarity.
        return np.asarray(self.embedder.encode(texts, normalize_embeddings=True), dtype="float32")


def fuse(rankings: list[list[int]]) -> list[int]:
    """Reciprocal rank fusion. It uses ranks because cosine and BM25 scores are not comparable."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] += 1 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def tokenize(text: str) -> list[str]:
    """Lowercase words. Identifiers such as "7123.1" and "800-207" stay whole."""
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())


def load_models():
    """Return the embedder and the reranker."""
    from sentence_transformers import CrossEncoder, SentenceTransformer  # slow import, and tests do not need it

    return SentenceTransformer(EMBED_MODEL, device="cpu"), CrossEncoder(RERANK_MODEL, device="cpu")
