"""PDF bytes to page-tagged text chunks."""

from dataclasses import dataclass
from threading import Lock

import pypdfium2 as pdfium
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_PAGES = 500

# PDFium is not thread-safe, and Streamlit runs every session in its own thread.
_pdfium_lock = Lock()


class PdfError(ValueError):
    """The PDF cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Chunk:
    page: int  # 1-based position in the file, which is what PDF viewers navigate by
    text: str


def extract_pages(data: bytes) -> list[str]:
    with _pdfium_lock:
        try:
            with pdfium.PdfDocument(data) as pdf:
                if len(pdf) > MAX_PAGES:
                    raise PdfError(f"This PDF has {len(pdf)} pages. The limit is {MAX_PAGES}.")
                return [_clean(page.get_textpage().get_text_range()) for page in pdf]
        except pdfium.PdfiumError as e:
            raise PdfError("Could not open this file. It is damaged, password-protected, or not a PDF.") from e


def chunk_pages(pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Split each page on its own, so that every chunk has exactly one page to cite."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = [Chunk(n, text) for n, page in enumerate(pages, 1) for text in splitter.split_text(page)]
    if not chunks:
        raise PdfError("No text found in this PDF. It is probably a scan, and OCR is not supported.")
    return chunks


def _clean(text: str) -> str:
    # PDFium marks a hyphen that only breaks a word across two lines as U+FFFE ("envi\uffferonment").
    return text.replace("\r\n", "\n").replace("\ufffe\n", "").replace("\ufffe", "").replace("\x00", "")
