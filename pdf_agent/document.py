"""Read a PDF into page-tagged chunks, and show where on the page a chunk is."""

from dataclasses import dataclass
from threading import Lock

import pypdfium2 as pdfium
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image, ImageChops, ImageDraw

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


def render_page(data: bytes, number: int, marks: list[tuple[str, str]]) -> Image.Image:
    """Draw a page with passages highlighted. The marks are (passage, color), and later ones cover earlier ones."""
    with _pdfium_lock, pdfium.PdfDocument(data) as pdf:
        page = pdf[number - 1]
        bitmap = page.render(scale=2)
        to_pixels = bitmap.get_posconv(page).to_bitmap
        image = bitmap.to_pil().convert("RGB")
        colors = Image.new("RGB", image.size, "white")
        draw = ImageDraw.Draw(colors)

        # Passages were cleaned and trimmed, so compare without whitespace and line-break marks.
        textpage = page.get_textpage()
        text = textpage.get_text_range()
        kept = [i for i, char in enumerate(text) if not char.isspace() and char not in "\ufffe\x00"]
        compact = "".join(text[i] for i in kept)
        for passage, color in marks:
            wanted = "".join(passage.split())
            start = compact.find(wanted)
            if start == -1:
                continue
            first, last = kept[start], kept[start + len(wanted) - 1]
            for n in range(textpage.count_rects(first, last - first + 1)):
                left, bottom, right, top = textpage.get_rect(n)
                (x0, y0), (x1, y1) = to_pixels(left, top), to_pixels(right, bottom)
                draw.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), fill=color)
        return ImageChops.multiply(image, colors)


def _clean(text: str) -> str:
    # PDFium marks a hyphen that only breaks a word across two lines as U+FFFE ("envi\uffferonment").
    return text.replace("\r\n", "\n").replace("\ufffe\n", "").replace("\ufffe", "").replace("\x00", "")
