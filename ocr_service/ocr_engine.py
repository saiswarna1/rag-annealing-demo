"""
The OCR engine: the EasyOCR code from main.py / utils.py / ai_model.py, cleaned up.

For every page:
  1. PDF page -> picture at OCR_DPI dots per inch    (utils.convert_pdf_to_images)
  2. grey, contrast x2, sharpen                       (main.extract_text_from_image)
  3. EasyOCR finds the words and their boxes
  4. words at the same height -> one line, left to right;
     a clearly bigger gap between two lines -> blank line (a new paragraph)

Changes compared with the original code:
  * no random brightness step (T.ColorJitter picked a different brightness on
    every run, so the same file could give different text)
  * no Google Translate and no BART classifier: the text never leaves this machine
  * lines are grouped by the height of the words, not a fixed 15 pixels, so it
    works the same at any DPI
  * paragraph gaps are kept as blank lines, so the chunker can cut there
  * pages stay in memory: no picture files written to disk and deleted again
"""
from __future__ import annotations

import io
import statistics
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import numpy as np
import pymupdf
from PIL import Image, ImageEnhance, ImageFile, ImageFilter, ImageSequence, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True   # as in the original: read slightly damaged images too

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
MAX_PIXELS = 40_000_000     # a very large page (poster, drawing) is rendered at a lower DPI to fit this
MIN_CONFIDENCE = 0.1        # EasyOCR guesses below this are almost always specks, not words
SAME_LINE = 0.5             # two words are on one line if their middles differ by < half a word height
PARAGRAPH_GAP = 0.75        # a gap between lines taller than this x line height starts a new paragraph


class FileError(Exception):
    """This file cannot be read (damaged, password-protected, or not a PDF/image)."""


@dataclass
class _Word:
    text: str
    left: float
    top: float
    bottom: float

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 1.0)


class OcrEngine:
    def __init__(self, languages: Sequence[str], dpi: int, model_dir: str):
        import easyocr   # slow to import: only when the service starts

        self.languages = list(languages)
        self.dpi = dpi
        # gpu=False as in the original code. download_enabled=False: the models are
        # already in the image (the OCR container has no internet).
        self.reader = easyocr.Reader(self.languages, gpu=False, verbose=False,
                                     model_storage_directory=model_dir, download_enabled=False)

    # ------------------------------------------------------------------ files

    def read(self, data: bytes, name: str, first: Optional[int] = None,
             last: Optional[int] = None) -> tuple[list[str], int]:
        """Text of pages first..last (1-based, both included; None = from the start / to the end),
        and the total number of pages in the file."""
        if _is_image(name):
            frames = list(_image_frames(data))
            first, last = _page_range(first, last, len(frames))
            return [self.read_picture(frame) for frame in frames[first - 1:last]], len(frames)

        with _open_pdf(data) as doc:
            first, last = _page_range(first, last, doc.page_count)
            pages = [self.read_picture(self._render(doc.load_page(number - 1)))
                     for number in range(first, last + 1)]
            return pages, doc.page_count

    def _render(self, page) -> Image.Image:
        """One PDF page as a grey picture (utils.convert_pdf_to_images, without the PNG file)."""
        zoom = self.dpi / 72          # PDF pages are measured in 1/72 inch
        area = page.rect.width * page.rect.height * zoom * zoom
        if area > MAX_PIXELS:
            zoom *= (MAX_PIXELS / area) ** 0.5
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
        return Image.frombytes("L", (pix.width, pix.height), pix.samples)

    # ------------------------------------------------------------------ one picture

    def read_picture(self, image: Image.Image) -> str:
        """main.extract_text_from_image: clean the picture up, OCR it, put the words in reading order."""
        grey = image.convert("L")
        grey = ImageEnhance.Contrast(grey).enhance(2)
        grey = grey.filter(ImageFilter.SHARPEN)
        results = self.reader.readtext(np.array(grey))
        return layout(results)


def layout(results) -> str:
    """EasyOCR results [(box, text, confidence), ...] -> text in reading order.

    Words whose middles are at about the same height form one line (sorted left to
    right). A blank line is put where the gap to the next line is clearly bigger
    than normal line spacing, so paragraphs and headings stay apart."""
    words = []
    for box, text, confidence in results:
        text = str(text).strip()
        if not text or confidence < MIN_CONFIDENCE:
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        words.append(_Word(text, min(xs), min(ys), max(ys)))
    if not words:
        return ""

    lines: list[list[_Word]] = []
    for word in sorted(words, key=lambda w: w.middle):
        if lines:
            line = lines[-1]
            top, bottom = min(w.top for w in line), max(w.bottom for w in line)
            if abs(word.middle - (top + bottom) / 2) < SAME_LINE * min(bottom - top, word.height):
                line.append(word)
                continue
        lines.append([word])

    line_height = statistics.median(max(w.bottom for w in l) - min(w.top for w in l) for l in lines)
    out: list[str] = []
    previous_bottom = None
    for line in lines:
        top = min(w.top for w in line)
        if previous_bottom is not None and top - previous_bottom > PARAGRAPH_GAP * line_height:
            out.append("")
        out.append(" ".join(w.text for w in sorted(line, key=lambda w: w.left)))
        previous_bottom = max(w.bottom for w in line)
    return "\n".join(out)


# ---------------------------------------------------------------------- helpers

def _is_image(name: str) -> bool:
    return name.lower().endswith(IMAGE_SUFFIXES)


def _open_pdf(data: bytes):
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:   # pymupdf raises several types for damaged files
        raise FileError(f"not a readable PDF ({exc})") from exc
    if doc.needs_pass and not doc.authenticate(""):
        doc.close()
        raise FileError("the PDF is password-protected")
    if doc.page_count == 0:
        doc.close()
        raise FileError("the PDF has no pages")
    return doc


def _image_frames(data: bytes) -> Iterator[Image.Image]:
    """Every page of an image (a TIFF can hold several; other images have one)."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError as exc:
        raise FileError("not a readable image (damaged, or not really a picture)") from exc
    except (OSError, Image.DecompressionBombError) as exc:
        raise FileError(f"not a readable image ({exc})") from exc
    for frame in ImageSequence.Iterator(image):
        yield frame.convert("L")


def _page_range(first: Optional[int], last: Optional[int], count: int) -> tuple[int, int]:
    first = first or 1
    last = min(last or count, count)
    if first < 1 or first > last:
        raise FileError(f"pages {first}-{last} do not exist (the file has {count} page(s))")
    return first, last
