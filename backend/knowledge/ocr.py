"""
OCR for scanned PDFs and images (when OCR_ENABLED=true).

The OCR itself runs in its own container (rag-ocr: EasyOCR on the CPU, code in
ocr_service/). For every document that needs OCR, the knowledge sync asks this module:
  * text already in data/ocr_cache/<fingerprint>.txt -> it is used straight away.
    A document is never OCR'd twice: not after a restart, a rename, a delete
    and re-add, or an EMBED_MODEL change.
  * otherwise the document waits its turn. ONE document at a time is OCR'd, in a
    background thread (status "waiting_ocr", then "ocr_running"), so the sync
    carries on with the other files meanwhile. When it is done the sync is woken
    up at once and indexes the text like any other file.

Long PDFs are sent OCR_PAGES_PER_JOB pages at a time. Each finished batch is kept
in data/ocr_cache/parts/, so after a restart (or if the OCR container stops half-way)
only the missing pages are read again.

The cache is named by content (fingerprint), not by file name: that is what makes
"never OCR'd twice" work after a rename. The readable copy, named after the file,
is data/extracted_text/<file name>.txt (written by the sync, see views.py).

If the OCR container cannot be reached, the document just waits ("waiting for
OCR: ...") and is tried again on the next sync run. If the container stops twice
while reading the same document (e.g. out of memory), that document is marked
"failed" instead of being tried forever.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pypdf

from backend import ocr_client
from backend.config import Settings
from backend.knowledge.extract import Extracted
from backend.knowledge.manifest import write_text_atomic

log = logging.getLogger("rag.ocr")

PAGE_BREAK = "\f"    # pages are separated by this in the cached text
MAX_CRASHES = 2      # the OCR container stopped this often on one document -> "failed"


@dataclass(frozen=True)
class OcrStep:
    state: str                      # "queued" | "running" | "failed" | "done" (text just became ready)
    detail: Optional[str] = None    # shown to the user next to the status


class OcrQueue:
    def __init__(self, settings: Settings, client=ocr_client, cache_dir: Optional[Path] = None,
                 on_done: Callable[[], None] = lambda: None, clock: Callable[[], float] = time.time):
        self.settings = settings
        self.client = client
        self.cache_dir = cache_dir or settings.data_dir / "ocr_cache"
        self.on_done = on_done            # wakes the sync up when a document is finished
        self.clock = clock
        self.reached = False              # set when a call really reached the OCR container

        self._lock = threading.Lock()
        self._active: Optional[dict] = None
        self._thread: Optional[threading.Thread] = None
        self._failed: dict[str, str] = {}     # fingerprint -> reason, handed to the sync once
        self._crashes: dict[str, int] = {}    # fingerprint -> times the OCR container stopped on it

    # ------------------------------------------------------------------ cache

    def has_text(self, fingerprint: str) -> bool:
        return self._cache_path(fingerprint).exists()

    def read_text(self, fingerprint: str) -> Extracted:
        """The OCR text as a document, with the offset where each page starts."""
        raw = self._cache_path(fingerprint).read_text(encoding="utf-8")
        text, page_starts = "", []
        for page in raw.split(PAGE_BREAK):
            if text:
                text += "\n\n"
            page_starts.append(len(text))
            text += page.strip()
        return Extracted(text, "ocr", page_starts if len(page_starts) > 1 else None)

    def _cache_path(self, fingerprint: str) -> Path:
        return self.cache_dir / f"{fingerprint}.txt"

    def _part_path(self, fingerprint: str, size: int, index: int) -> Path:
        return self.cache_dir / "parts" / f"{fingerprint}.{size}.{index:03d}.txt"

    # ------------------------------------------------------------------ used by the sync

    def request(self, source: str, path: Path, fingerprint: str) -> OcrStep:
        """Where is this document in the OCR queue? Starts it if it is its turn.
        Raises ocr_client.OcrServiceError if the OCR container cannot be reached."""
        with self._lock:
            if fingerprint in self._failed:
                return OcrStep("failed", self._failed.pop(fingerprint))
            job = self._active
            if job and job["fingerprint"] == fingerprint:
                return OcrStep("running", _progress(job))
            if job:
                return OcrStep("queued", f"waiting for its turn (OCR is reading {job['source']} now)")
        if self.has_text(fingerprint):   # finished between the sync's own check and this one
            return OcrStep("done")

        self.client.health(self.settings)   # unreachable -> OcrServiceError: the file waits
        self.reached = True
        job = {"source": source, "path": path, "fingerprint": fingerprint,
               "started_at": self.clock(), "pages": None, "total_pages": None}
        with self._lock:   # only the sync calls request(), so nothing else can start a job meanwhile
            self._active = job
            self._thread = threading.Thread(target=self._run, args=(job,), name="ocr", daemon=True)
            self._thread.start()
        log.info("OCR started: %s", source)
        return OcrStep("running")

    def status(self) -> dict:
        with self._lock:
            job = self._active
            if not job:
                return {"enabled": True, "current": None}
            return {"enabled": True, "current": {
                "name": job["source"],
                "pages": _progress(job),
                "state": "running",
                "seconds": round(self.clock() - job["started_at"]),
            }}

    # ------------------------------------------------------------------ the background thread

    def _run(self, job: dict) -> None:
        fingerprint, source = job["fingerprint"], job["source"]
        error: Optional[str] = None
        try:
            error = self._read_document(job)
        except ocr_client.OcrServiceError as exc:
            self._crashes[fingerprint] = self._crashes.get(fingerprint, 0) + 1
            if self._crashes[fingerprint] >= MAX_CRASHES:
                error = (f"the OCR container stopped {MAX_CRASHES} times while reading this file "
                         f"(out of memory?) - {exc}")
            else:
                log.warning("OCR of %s was interrupted (%s) - it will be tried again", source, exc)
        except Exception as exc:   # a bug: report it on this file, keep the app running
            log.exception("OCR of %s crashed", source)
            error = f"unexpected OCR error: {exc}"

        with self._lock:
            if error:
                self._failed[fingerprint] = error
            self._active = None
        if error:
            log.warning("OCR failed: %s - %s", source, error)
        elif self.has_text(fingerprint):
            self._crashes.pop(fingerprint, None)
            pages = job["total_pages"]
            log.info("OCR finished: %s%s in %.0f s", source, f" ({pages} pages)" if pages else "",
                     self.clock() - job["started_at"])
        self.on_done()

    def _read_document(self, job: dict) -> Optional[str]:
        """OCR the whole document, batch by batch, and cache the text.
        Returns why the file cannot be read, or None when its text is cached."""
        fingerprint, path = job["fingerprint"], job["path"]
        total = _page_count(path) if path.suffix.lower() == ".pdf" else None
        size = self.settings.ocr_pages_per_job
        batches = ([(first, min(first + size - 1, total)) for first in range(1, total + 1, size)]
                   if total else [None])   # images, and PDFs pypdf cannot count: in one go
        job["total_pages"] = total

        pages: list[str] = []
        for index, batch in enumerate(batches):
            part = self._part_path(fingerprint, size, index) if len(batches) > 1 else None
            if part and part.exists():   # read before a restart
                pages += part.read_text(encoding="utf-8").split(PAGE_BREAK)
                continue
            job["pages"] = batch
            try:
                texts = self.client.read_pages(self.settings, path, *(batch or (None, None)))
            except ocr_client.OcrFileError as exc:
                return str(exc)
            texts = [_clean(text) for text in texts]
            if batch:   # exactly one entry per page, so page numbers stay right
                texts = _fit(texts, batch[1] - batch[0] + 1)
            if part:
                write_text_atomic(part, PAGE_BREAK.join(texts))
            pages += texts

        for leftover in (self.cache_dir / "parts").glob(f"{fingerprint}.*"):
            leftover.unlink(missing_ok=True)
        if not any(pages):
            return "OCR finished but found no text in this document"
        write_text_atomic(self._cache_path(fingerprint), PAGE_BREAK.join(pages))
        return None


# ---------------------------------------------------------------------- helpers

def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\x00", "").replace(PAGE_BREAK, "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _progress(job: dict) -> Optional[str]:
    if job.get("pages") and (job.get("total_pages") or 0) > 1:
        first, last = job["pages"]
        return f"pages {first}-{last} of {job['total_pages']}"
    return None


def _page_count(path: Path) -> Optional[int]:
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            return None
        return len(reader.pages)
    except Exception:
        return None


def _fit(pages: list[str], expected: int) -> list[str]:
    """Exactly `expected` pages: pad with empty pages, or fold extras into the last one."""
    if len(pages) < expected:
        return pages + [""] * (expected - len(pages))
    if len(pages) > expected:
        return pages[:expected - 1] + ["\n\n".join(pages[expected - 1:])]
    return pages
