"""
Readable copies of what the app made of each document, named after the file:

  data/extracted_text/<file name>.txt   the text read out of the document (from the file
                                        itself, or by OCR) - exactly what the chunker gets,
                                        page by page
  data/chunks/<file name>.txt           the chunks it was cut into, exactly as stored in
                                        ChromaDB, with their page numbers

They are only for you to look at: the app never reads them back, and editing them
changes nothing. They are rewritten whenever a document is indexed again, and
deleted when it leaves data/raw (or can no longer be read).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from backend.knowledge.extract import Extracted
from backend.knowledge.manifest import write_text_atomic

TEXT_DIR = "extracted_text"
CHUNKS_DIR = "chunks"

_HOW = {
    "text": "read from the text file",
    "docx": "read from the Word file",
    "pdf_text": "read from the text inside the PDF (no OCR needed)",
    "ocr": "read by OCR (EasyOCR)",
}


def paths(data_dir: Path, source: str) -> tuple[Path, Path]:
    """data/extracted_text/<source>.txt and data/chunks/<source>.txt"""
    name = f"{source}.txt"
    return data_dir / TEXT_DIR / name, data_dir / CHUNKS_DIR / name


def exist(data_dir: Path, source: str) -> bool:
    return all(path.exists() for path in paths(data_dir, source))


def write(data_dir: Path, source: str, document: Optional[Extracted],
          chunks: Sequence[tuple[int, Optional[int], str]]) -> None:
    """document=None: the text cannot be shown (e.g. its OCR text is gone), only the chunks."""
    text_path, chunks_path = paths(data_dir, source)
    if document is not None:
        write_text_atomic(text_path, _text_view(source, document))
    write_text_atomic(chunks_path, _chunks_view(source, chunks))


def remove(data_dir: Path, source: str) -> None:
    for path in paths(data_dir, source):
        path.unlink(missing_ok=True)


def _text_view(source: str, document: Extracted) -> str:
    starts = list(document.page_starts or [0])
    ends = starts[1:] + [len(document.text)]
    pages = [document.text[a:b].strip() for a, b in zip(starts, ends)]
    header = (f"{source} - {_HOW.get(document.method, document.method)}"
              + (f", {len(pages)} pages" if document.page_starts else "")
              + f", {len(document.text):,} characters.\n"
              "This is the text the chunker gets. Made by the app for you to look at - editing it changes nothing.\n")
    if not document.page_starts:
        return f"{header}\n{document.text.strip()}\n"
    return header + "".join(f"\n{_rule(f'page {number}')}\n{page}\n" for number, page in enumerate(pages, 1))


def _chunks_view(source: str, chunks: Sequence[tuple[int, Optional[int], str]]) -> str:
    total = len(chunks)
    header = (f"{source} - {total} chunk{'' if total == 1 else 's'}, exactly as stored in ChromaDB.\n"
              "Neighbouring chunks overlap a little (CHUNK_OVERLAP_CHARS), so a sentence cut at an edge "
              "is still whole in one of them.\n")
    body = ""
    for number, page, text in chunks:
        label = f"chunk {number + 1} of {total}" + (f" - page {page}" if page else "") + f" - {len(text):,} characters"
        body += f"\n{_rule(label)}\n{text}\n"
    return header + body


def _rule(label: str) -> str:
    return f"==================== {label} ===================="
