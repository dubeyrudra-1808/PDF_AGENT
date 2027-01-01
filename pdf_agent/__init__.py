"""Question answering over a PDF, with page citations."""

from pathlib import Path


def version() -> int:
    """Changes whenever a file of this package changes."""
    return max(file.stat().st_mtime_ns for file in Path(__file__).parent.glob("*.py"))


LOADED = version()
