import zlib

import numpy as np
import pytest

from pdf_agent.index import tokenize


def make_pdf(*pages: str) -> bytes:
    """A minimal PDF with one line of text per page. PDFium rebuilds the missing xref table."""
    kids = " ".join(f"{10 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "1 0 obj <</Type/Catalog/Pages 2 0 R>> endobj",
        f"2 0 obj <</Type/Pages/Kids[{kids}]/Count {len(pages)}>> endobj",
        "3 0 obj <</Type/Font/Subtype/Type1/BaseFont/Helvetica>> endobj",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET"
        objects.append(
            f"{10 + 2 * i} 0 obj <</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
            f"/Resources<</Font<</F1 3 0 R>>>>/Contents {11 + 2 * i} 0 R>> endobj"
        )
        objects.append(f"{11 + 2 * i} 0 obj <</Length {len(stream)}>> stream\n{stream}\nendstream endobj")
    return ("%PDF-1.4\n" + "\n".join(objects) + "\ntrailer <</Root 1 0 R>>\n%%EOF").encode()


class WordEmbedder:
    """Stands in for the real model: texts that share words get similar vectors."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = np.full((len(texts), 256), 1e-6)
        for row, text in zip(vectors, texts, strict=True):
            for word in text.lower().split():
                row[zlib.crc32(word.strip("?.,").encode()) % 256] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class WordReranker:
    """Stands in for the real model: the score is the number of shared words."""

    def predict(self, pairs):
        return np.array([len(set(tokenize(query)) & set(tokenize(text))) for query, text in pairs], dtype=float)


@pytest.fixture
def models():
    return WordEmbedder(), WordReranker()
