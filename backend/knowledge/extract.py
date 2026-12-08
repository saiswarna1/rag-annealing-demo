"""
Read the text out of a document.

Supported: .txt .md .docx .pdf, and images (.png .jpg .jpeg .tif .tiff .bmp)
when OCR is on.
With OCR_ENABLED=true, images and scanned PDFs are read by the OCR container
(rag-ocr, EasyOCR - see ocr.py). Normal (digital) PDFs are read from the text
inside them, which is exact and instant - unless OCR_PDFS=always sends every
PDF to OCR.
For PDFs we also return where each page starts in the text, so every chunk
can say which page it came from.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import docx
import pypdf
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table

SUPPORTED_SUFFIXES = (".txt", ".md", ".docx", ".pdf")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")   # need OCR


class ExtractError(Exception):
    """The file could not be read. The message is shown to the user as the reason."""


@dataclass
class Extracted:
    text: str
    method: str                                # "text" | "docx" | "pdf_text" | "ocr"
    page_starts: Optional[list[int]] = None    # PDFs: character offset where each page starts


def method_for(path: Path, ocr_enabled: bool, ocr_pdfs: str = "auto") -> Optional[str]:
    """How this file will be read, or None if its type is not supported.
    "pdf_auto" = decide by looking inside the PDF (has_text_layer)."""
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return "text"
    if suffix == ".docx":
        return "docx"
    if suffix == ".pdf":
        if not ocr_enabled:
            return "pdf_text"
        return "ocr" if ocr_pdfs == "always" else "pdf_auto"
    if suffix in IMAGE_SUFFIXES and ocr_enabled:
        return "ocr"
    return None


def has_text_layer(path: Path) -> bool:
    """True for a normal (digital) PDF: at least half of its pages contain text.
    A scan has (almost) no text on every page - its pages are pictures."""
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            return False
        counts = [len("".join((page.extract_text() or "").split())) for page in reader.pages]
    except Exception:  # damaged file: let OCR have a go (and report it if it fails too)
        return False
    return bool(counts) and 2 * sum(c >= 20 for c in counts) >= len(counts)


def unsupported_reason(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return f"{suffix} images need OCR - set OCR_ENABLED=true in .env"
    return (f"{suffix or 'a file without an extension'} is not supported - "
            f"use .txt .md .docx .pdf (or images with OCR on)")


def extract(path: Path, method: str) -> Extracted:
    if method == "text":
        return Extracted(_clean(_read_text_file(path)), method)
    if method == "docx":
        return Extracted(_clean(_read_docx(path)), method)
    if method == "pdf_text":
        text, page_starts = _read_pdf(path)
        return Extracted(text, method, page_starts)
    if method == "ocr":
        raise ExtractError("OCR text comes from the OCR queue, not from extract()")
    raise ExtractError(f"no reader for {method!r}")


def _clean(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    # UTF-8 first; Shift-JIS (cp932) is common for Japanese documents.
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    try:
        document = docx.Document(str(path))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError) as exc:
        raise ExtractError(f"not a valid .docx file ({exc})") from exc

    blocks: list[str] = []
    for item in document.iter_inner_content():  # paragraphs and tables, in document order
        if isinstance(item, Table):
            for row in item.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))
        elif item.text.strip():
            blocks.append(item.text.strip())
    return "\n\n".join(blocks)


def _read_pdf(path: Path) -> tuple[str, list[int]]:
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractError("the PDF is password-protected")
        pages = [_clean(page.extract_text() or "").strip() for page in reader.pages]
    except ExtractError:
        raise
    except Exception as exc:  # pypdf raises many different error types for damaged files
        raise ExtractError(f"could not read the PDF ({exc})") from exc

    if not any(pages):
        raise ExtractError(
            "no text found in this PDF - it is probably scanned. "
            "Set OCR_ENABLED=true in .env to read it with OCR"
        )

    text, page_starts = "", []
    for page_text in pages:
        if text:
            text += "\n\n"
        page_starts.append(len(text))
        text += page_text
    return text, page_starts
