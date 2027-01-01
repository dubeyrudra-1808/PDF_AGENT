from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_pdf
from PIL import Image, ImageChops

from pdf_agent import document
from pdf_agent.document import PdfError, chunk_pages, extract_pages, render_page


def test_chunks_keep_their_page_number():
    chunks = chunk_pages(extract_pages(make_pdf("first page", "second page")))
    assert [(c.page, c.text) for c in chunks] == [(1, "first page"), (2, "second page")]


def test_blank_pages_do_not_shift_page_numbers():
    assert [c.page for c in chunk_pages(["one", "", "three"])] == [1, 3]


def test_long_pages_are_split_with_overlap():
    words = " ".join(f"w{i}" for i in range(300))
    first, second, *_ = chunk_pages([words], size=200, overlap=50)
    assert len(first.text) <= 200
    assert first.text.split()[-1] in second.text.split()


def test_words_broken_across_lines_are_joined():
    assert document._clean("envi\ufffe\nronment and sys\uffferonize\r\nnext") == "environment and sysronize\nnext"


@pytest.mark.parametrize("data", [b"", b"not a pdf", b"%PDF-1.4 truncated"])
def test_unreadable_file_is_a_user_facing_error(data):
    with pytest.raises(PdfError, match="Could not open"):
        extract_pages(data)


def test_scan_without_text_is_a_user_facing_error():
    with pytest.raises(PdfError, match="OCR"):
        chunk_pages(extract_pages(make_pdf("", "")))


def test_page_limit(monkeypatch):
    monkeypatch.setattr(document, "MAX_PAGES", 1)
    with pytest.raises(PdfError, match="2 pages"):
        extract_pages(make_pdf("a", "b"))


def test_parallel_sessions_can_extract_at_the_same_time():
    pdfs = [make_pdf(*[f"doc {n} page {p}" for p in range(20)]) for n in range(8)]
    with ThreadPoolExecutor(8) as pool:
        for n, pages in enumerate(pool.map(extract_pages, pdfs)):
            assert pages == [f"doc {n} page {p}" for p in range(20)]


def box_of(color, image):
    """The area that has exactly this color."""
    return (
        ImageChops.difference(image, Image.new("RGB", image.size, color))
        .convert("L")
        .point(lambda d: 255 * (d == 0))
        .getbbox()
    )


def test_passages_are_highlighted_where_they_stand():
    data = make_pdf("other page", "before the passage after")
    image = render_page(
        data, 2, [("before the passage after", "#ffff00"), ("the  passage", "#00ff00")]
    )  # spacing differs
    left, top, right, bottom = box_of("#00ff00", image)
    everything = box_of("#ffff00", image)
    assert everything[0] < left < right < everything[2]
    assert top < (792 - 700) * 2 <= bottom + 1  # the text stands at y=700 of 792, drawn at double size


def test_unknown_passage_leaves_the_page_unmarked():
    assert box_of("#ffff00", render_page(make_pdf("some text"), 1, [("not there", "#ffff00")])) is None
