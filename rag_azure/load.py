"""Load documents, keeping the file name and page number of every piece of text.

Reused from https://github.com/piterramon33/rag-over-your-docs (rag/load.py).
"""
from dataclasses import dataclass
from pathlib import Path

TEXT_EXTS = {".txt", ".md"}
EXTS = TEXT_EXTS | {".pdf"}


@dataclass
class Page:
    text: str
    source: str  # file name
    page: int | None  # 1-based page for PDFs, None for plain text files


def list_files(folder: str | Path) -> list[Path]:
    """The supported files under a folder, sorted. Sources are identified by file name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    return [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in EXTS]


def load(folder: str | Path, only: set[str] | None = None) -> list[Page]:
    """All pages under a folder, or only those of the files named in `only`."""
    pages: list[Page] = []
    for path in list_files(folder):
        if only is not None and path.name not in only:
            continue
        ext = path.suffix.lower()
        if ext == ".pdf":
            from pypdf import PdfReader

            for i, pdf_page in enumerate(PdfReader(path).pages, start=1):
                text = (pdf_page.extract_text() or "").strip()
                if text:
                    pages.append(Page(text, path.name, i))
        elif ext in TEXT_EXTS:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                pages.append(Page(text, path.name, None))
    return pages
