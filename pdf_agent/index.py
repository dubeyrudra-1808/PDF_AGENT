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
OVERVIEW_PARTS = 6
# A question made only of these words asks about the document as a whole, and no single passage answers that.
OVERVIEW_WORDS = set(
    """a about all an and are brief briefly bullet bullets can contain contains content contents could cover covers
    describe discuss do document does dr explain file findings for from gist give goal have i idea ideas important in is
    it key know learn main major me message most of on or outline overview paper pdf please point points purpose quick
    quickly report s say says sentence sentences short should simple subject sum summarise summarize summary takeaway
    takeaways talk tell terms text that the theme themes there these thing things this tl to topic topics up us was what
    who whole with words you""".split()  # noqa: SIM905
)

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

    def select(self, question: str) -> list[Chunk]:
        """Return what the model should read to answer the question."""
        return self.overview() if asks_for_overview(question) else self.search(question)

    def overview(self) -> list[Chunk]:
        """The passages that introduce or conclude the document, and samples spread evenly over it."""
        found = self.search("abstract, executive summary, introduction, purpose, scope, conclusions", k=OVERVIEW_PARTS)
        samples = self.chunks[:: -(-len(self.chunks) // OVERVIEW_PARTS)]
        return sorted(dict.fromkeys(found + samples), key=lambda chunk: chunk.page)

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


def matching_sentences(claim: str, passages: list[str], k: int = 3) -> list[str]:
    """The sentences of the passages that share the most telling words with the claim."""
    sentences = {s.strip() for p in passages for s in re.split(r"(?<=[.!?;])\s+|\n(?=[•-])", p) if s.strip()}
    # Passages overlap and start in the middle of sentences. Keep only the longest version of each.
    whole = [s for s in sorted(sentences) if not any(s != other and s in other for other in sentences)]
    return [whole[i] for i in BM25(whole).rank(claim, k)]


def tokenize(text: str) -> list[str]:
    """Lowercase words. Identifiers such as "7123.1" and "800-207" stay whole."""
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())


def asks_for_overview(question: str) -> bool:
    return all(word in OVERVIEW_WORDS or word.isdigit() for word in tokenize(question))


def load_models():
    """Return the embedder and the reranker."""
    from sentence_transformers import CrossEncoder, SentenceTransformer  # slow import, and tests do not need it

    return SentenceTransformer(EMBED_MODEL, device="cpu"), CrossEncoder(RERANK_MODEL, device="cpu")
