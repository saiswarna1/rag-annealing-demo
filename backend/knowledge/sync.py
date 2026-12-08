"""
Knowledge sync: keeps ChromaDB in step with the files in data/raw/.

It lives inside the backend, so it only ever runs while the app is running:
  * every SYNC_INTERVAL_SEC seconds, and
  * immediately when "Sync now" is used (POST /api/knowledge/sync).
Files added while the app is stopped are picked up at the next start.

Each run:
  1. list data/raw/ (a file still being copied waits for the next run)
  2. compare every file with data/knowledge.json:
       unchanged and indexed  -> skipped: no reading, no OCR, no embedding, no DB write
       new or changed         -> read -> chunk -> embed -> Chroma -> "ready"
       gone from the folder   -> its chunks are deleted from Chroma
  3. save knowledge.json after every file, so progress survives a restart
  4. keep readable copies for you: data/extracted_text/<file>.txt (the text the
     chunker gets) and data/chunks/<file>.txt (the chunks) - see views.py

With OCR on, scanned PDFs and images first go through the OCR queue (ocr.py),
which sends them to the rag-ocr container one document at a time
("waiting_ocr" -> "ocr_running"); the sync carries on with the other files
meanwhile. When the OCR text is ready the sync is woken up at once, and the
text is indexed like any other file. OCR text is cached, so it is never redone.

If Ollama or Chroma is unreachable, the run stops and the file stays
"pending" - it is tried again next run. A file that cannot be read (e.g. a
scanned PDF without OCR) is marked "failed" and is only retried when it
changes or when "Sync now" is used.
"""
from __future__ import annotations

import asyncio
import fcntl
import logging
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence

from backend.config import Settings
from backend.knowledge import chunker, extract, scanner, views
from backend.knowledge.index import ChromaIndex, Interrupted
from backend.knowledge.manifest import Manifest, now_iso
from backend.knowledge.ocr import OcrQueue
from backend.ocr_client import OcrServiceError
from backend.ollama_client import OllamaError
from backend.store import StoreError

log = logging.getLogger("rag.knowledge")


class Index(Protocol):
    """Where chunks go: ChromaIndex in the app, an in-memory fake in the tests."""
    collection_name: str

    def add(self, source: str, fingerprint: str, method: str, chunks: Sequence[chunker.Chunk],
            page_starts: Optional[Sequence[int]], should_stop: Callable[[], bool]) -> int: ...
    def remove(self, source: str, collections: Iterable[str]) -> None: ...
    def count(self) -> int: ...
    def count_source(self, source: str) -> int: ...
    def sources(self) -> set[str]: ...
    def chunks(self, source: str) -> list[tuple[int, Optional[int], str]]: ...


@dataclass
class RunSummary:
    indexed: int = 0        # new or changed files that are now ready
    unchanged: int = 0      # already up to date - skipped
    removed: int = 0        # deleted from the folder -> chunks deleted
    failed: int = 0         # could not be read this run
    waiting: int = 0        # still being copied - next run
    ocr: int = 0            # waiting for OCR, or being OCR'd
    stopped: Optional[str] = None  # why the run stopped early
    finished_at: Optional[str] = None
    seconds: float = 0.0

    def describe(self) -> str:
        text = (f"{self.indexed} indexed, {self.unchanged} unchanged, {self.removed} removed, "
                f"{self.failed} failed, {self.waiting} still copying"
                + (f", {self.ocr} in OCR" if self.ocr else "") + f" ({self.seconds:.1f} s)")
        return text + (f" - stopped early: {self.stopped}" if self.stopped else "")


class _ServiceDown(Exception):
    """Ollama or Chroma is unreachable: stop this run, try again next time."""


class KnowledgeSync:
    def __init__(
        self,
        settings: Settings,
        index: Optional[Index] = None,
        raw_dir: Optional[Path] = None,
        manifest_path: Optional[Path] = None,
        settle_seconds: float = scanner.SETTLE_SECONDS,
        ocr: Optional[OcrQueue] = None,
    ):
        self.settings = settings
        self.index: Index = index or ChromaIndex(settings)
        self.raw_dir = raw_dir or settings.data_dir / "raw"
        self.manifest_path = manifest_path or settings.data_dir / "knowledge.json"
        self.settle_seconds = settle_seconds
        self.manifest = Manifest(self.manifest_path)
        self.data_dir = self.manifest_path.parent           # readable copies go in here (views.py)
        self._views_tried: set[tuple[str, str]] = set()     # (file, fingerprint) copies were made for
        self.ocr: Optional[OcrQueue] = ocr or (
            OcrQueue(settings, on_done=self.wake_from_thread) if settings.ocr_enabled else None)
        self._ocr_problem: Optional[str] = None      # why OCR is unavailable right now (logged once)
        self._ocr_down: Optional[str] = None         # set during a run once OCR turned out unreachable
        self._pdf_methods: dict[str, str] = {}       # fingerprint -> "pdf_text" | "ocr" (OCR_PDFS=auto)

        self.running = False
        self.completed_runs = 0
        self.last_run: Optional[RunSummary] = None
        self.disabled_reason: Optional[str] = None

        self._run_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._retry_failed = False
        self._lock_file = None

    # ------------------------------------------------------------------ loop

    async def run_forever(self) -> None:
        """Started by the backend at startup; ends when the backend stops."""
        if not self._acquire_lock():
            return
        self._wake = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self._mark_interrupted_as_pending()
        log.info("knowledge sync started: checking %s every %d s", self.raw_dir, self.settings.sync_interval_sec)
        try:
            while not self._stop.is_set():
                retry_failed, self._retry_failed = self._retry_failed, False
                summary: Optional[RunSummary] = None
                try:
                    summary = await asyncio.to_thread(self.sync_once, retry_failed)
                except Exception:
                    log.exception("knowledge sync run crashed - trying again next time")

                delay: float = self.settings.sync_interval_sec
                if summary and summary.waiting:
                    delay = min(delay, self.settle_seconds + 1)  # come back soon for files still copying
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
                self._wake.clear()
        finally:
            self._release_lock()

    def request_sync(self, retry_failed: bool = True) -> bool:
        """Run now (or right after the current run). False if the sync is not running.
        Call from the event loop (an async endpoint)."""
        if self._wake is None or self._stop.is_set():
            return False
        self._retry_failed = self._retry_failed or retry_failed
        self._wake.set()
        return True

    def wake_from_thread(self) -> None:
        """Like request_sync, but safe to call from another thread (the OCR thread)."""
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self.request_sync, False)

    def stop(self) -> None:
        self._stop.set()
        if self._wake is not None:
            self._wake.set()

    # ------------------------------------------------------------------ one run

    def sync_once(self, retry_failed: bool = False) -> RunSummary:
        with self._run_lock:
            self.running = True
            started = time.perf_counter()
            summary = RunSummary()
            try:
                self._run(summary, retry_failed)
            except _ServiceDown as exc:
                summary.stopped = str(exc)
            except Interrupted:
                summary.stopped = "the app is shutting down"
            finally:
                summary.seconds = round(time.perf_counter() - started, 2)
                summary.finished_at = now_iso()
                self.last_run = summary
                self.completed_runs += 1
                self.running = False

        nothing_happened = not (summary.indexed or summary.removed or summary.failed or summary.stopped)
        if self.completed_runs == 1 or not nothing_happened:
            log.info("sync: %s", summary.describe())
        return summary

    def _run(self, summary: RunSummary, retry_failed: bool) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        files = scanner.scan(self.raw_dir)
        current = self.index.collection_name
        self._check_chroma_matches(current)
        self._ocr_down = None

        for key in self.manifest.keys():
            if key not in files:
                entry = self.manifest.get(key) or {}
                self._service(lambda: self.index.remove(key, list(entry.get("indexed", {}))))
                self.manifest.remove(key)
                views.remove(self.data_dir, key)
                summary.removed += 1
                log.info("removed %s (deleted from data/raw)", key)

        now = time.time()
        for key, info in files.items():
            if self._stop.is_set():
                raise Interrupted()
            self._sync_file(key, info, current, now, retry_failed, summary)

    def _sync_file(self, key: str, info: scanner.FileInfo, current: str, now: float,
                   retry_failed: bool, summary: RunSummary) -> None:
        entry = self.manifest.get(key)
        method = extract.method_for(info.path, self.settings.ocr_enabled, self.settings.ocr_pdfs)

        if method is None:
            reason = extract.unsupported_reason(info.path)
            if not entry or entry.get("status") != "unsupported" or entry.get("error") != reason:
                self.manifest.put(key, {
                    "status": "unsupported", "method": None, "chunks": 0,
                    "size": info.size, "mtime": info.mtime, "indexed": {},
                    "error": reason,
                    "first_seen": (entry or {}).get("first_seen", now_iso()), "updated_at": now_iso(),
                })
            return

        if not scanner.is_settled(info, self.settle_seconds, now):
            summary.waiting += 1
            return

        same_stat = bool(entry and entry.get("fingerprint") and entry.get("size") == info.size
                         and entry.get("mtime") == info.mtime)
        fingerprint = entry["fingerprint"] if same_stat else scanner.fingerprint(info.path)
        if method == "pdf_auto":
            method = self._pdf_method(info.path, fingerprint)

        done = (entry or {}).get("indexed", {}).get(current)
        if done and done["fingerprint"] == fingerprint and done["method"] == method:
            # Already in Chroma with exactly this content: nothing to do.
            if not same_stat or entry.get("status") != "ready":
                entry.update(fingerprint=fingerprint, size=info.size, mtime=info.mtime,
                             status="ready", error=None, chunks=done["chunks"])
                self.manifest.put(key, entry)
            if not views.exist(self.data_dir, key) and (key, fingerprint) not in self._views_tried:
                self._write_views(key, fingerprint, self._document_or_none(info.path, method, fingerprint))
            summary.unchanged += 1
            return

        if (entry and entry.get("status") == "failed" and entry.get("fingerprint") == fingerprint
                and entry.get("method") == method and not retry_failed):
            return  # stays failed until the file changes, or "Sync now" retries it

        if method == "ocr" and not self.ocr.has_text(fingerprint):
            self._wait_for_ocr(key, info, fingerprint, method, entry, summary)
            return

        self._index_file(key, info, fingerprint, method, entry, current, summary)

    def _pdf_method(self, path: Path, fingerprint: str) -> str:
        """OCR_PDFS=auto: a digital PDF is read from its own text (exact, instant);
        only a scan goes to OCR. Decided once per file version."""
        if fingerprint not in self._pdf_methods:
            self._pdf_methods[fingerprint] = "pdf_text" if extract.has_text_layer(path) else "ocr"
        return self._pdf_methods[fingerprint]

    def _wait_for_ocr(self, key: str, info: scanner.FileInfo, fingerprint: str, method: str,
                      entry: Optional[dict], summary: RunSummary) -> None:
        """Not OCR'd yet: queue it (or check its place in the queue) and move on.
        Its old chunks, if any, stay searchable until the new text replaces them."""
        entry = entry or {"first_seen": now_iso(), "indexed": {}, "chunks": 0}
        entry.update(fingerprint=fingerprint, size=info.size, mtime=info.mtime, method=method)

        step = None
        if not self._ocr_down:
            step = self._ocr_call(lambda: self.ocr.request(key, info.path, fingerprint))
        if step is not None and step.state == "failed":
            self._fail(key, entry, f"OCR failed: {step.detail}", summary)
            return
        if step is not None and step.state == "done":   # last part just came together: index it now
            self._index_file(key, info, fingerprint, method, entry, self.index.collection_name, summary)
            return

        if step is None:
            status, note = "waiting_ocr", f"waiting for OCR: {self._ocr_down}"
        else:
            status, note = ("ocr_running" if step.state == "running" else "waiting_ocr"), step.detail
        summary.ocr += 1
        if (entry.get("status"), entry.get("error")) != (status, note) or entry.get("updated_at") is None:
            entry.update(status=status, error=note, updated_at=now_iso())
            self.manifest.put(key, entry)
        elif self.manifest.get(key) != entry:   # size/mtime/fingerprint changed
            self.manifest.put(key, entry)

    def _ocr_call(self, fn):
        """Run an OCR step; if the OCR containers are unreachable, note it (log it once)
        and return None - the affected files simply wait, everything else carries on."""
        self.ocr.reached = False
        try:
            result = fn()
        except OcrServiceError as exc:
            self._ocr_down = str(exc)
            if self._ocr_problem != str(exc):
                log.warning("OCR is unavailable: %s", exc)
                self._ocr_problem = str(exc)
            return None
        if self._ocr_problem and self.ocr.reached:   # only a real successful contact counts
            log.info("OCR is available again")
            self._ocr_problem = None
        return result

    def _index_file(self, key: str, info: scanner.FileInfo, fingerprint: str, method: str,
                    entry: Optional[dict], current: str, summary: RunSummary) -> None:
        entry = entry or {"first_seen": now_iso()}
        entry.setdefault("indexed", {}).pop(current, None)  # never claim "indexed" while (re)indexing
        entry.update(fingerprint=fingerprint, size=info.size, mtime=info.mtime, method=method,
                     status="processing", error=None, chunks=0, updated_at=now_iso())
        self.manifest.put(key, entry)

        started = time.perf_counter()
        try:
            document = (self.ocr.read_text(fingerprint) if method == "ocr"
                        else extract.extract(info.path, method))
            chunks = chunker.chunk_text(document.text, self.settings.chunk_size_chars,
                                        self.settings.chunk_overlap_chars)
            if not chunks:
                raise extract.ExtractError("no text found in this file")
            count = self.index.add(key, fingerprint, method, chunks, document.page_starts,
                                   should_stop=self._stop.is_set)
        except (OllamaError, StoreError) as exc:
            entry.update(status="pending", error=f"waiting to retry: {exc}")
            self.manifest.put(key, entry)
            raise _ServiceDown(str(exc)) from exc
        except Interrupted:
            entry.update(status="pending", error=None)
            self.manifest.put(key, entry)
            raise
        except extract.ExtractError as exc:
            self._fail(key, entry, str(exc), summary)
            return
        except Exception as exc:  # a bug: report it on this file and keep the app running
            log.exception("unexpected error while indexing %s", key)
            self._fail(key, entry, f"unexpected error: {exc}", summary)
            return

        entry["indexed"][current] = {"fingerprint": fingerprint, "method": method,
                                     "chunks": count, "at": now_iso()}
        entry.update(status="ready", error=None, chunks=count, updated_at=now_iso(),
                     seconds=round(time.perf_counter() - started, 2))
        self.manifest.put(key, entry)
        summary.indexed += 1
        log.info("indexed %s: %d chunk%s in %.1f s", key, count, "" if count == 1 else "s", entry["seconds"])
        self._write_views(key, fingerprint, document)

    def _write_views(self, key: str, fingerprint: str, document: Optional[extract.Extracted]) -> None:
        """Readable copies (data/extracted_text, data/chunks). Only for looking at:
        a problem here is logged and never stops the sync."""
        self._views_tried.add((key, fingerprint))
        try:
            views.write(self.data_dir, key, document, self._service(lambda: self.index.chunks(key)))
        except OSError as exc:
            log.warning("could not write the readable copies of %s: %s", key, exc)

    def _document_or_none(self, path: Path, method: str, fingerprint: str) -> Optional[extract.Extracted]:
        """The document's text again (no OCR: only from the OCR cache), or None if not available."""
        try:
            if method == "ocr":
                return self.ocr.read_text(fingerprint) if self.ocr and self.ocr.has_text(fingerprint) else None
            return extract.extract(path, method)
        except (extract.ExtractError, OSError):
            return None

    def _fail(self, key: str, entry: dict, reason: str, summary: RunSummary) -> None:
        # Take out chunks of an older version of this file, so nothing stale stays searchable.
        self._service(lambda: self.index.remove(key, [self.index.collection_name]))
        views.remove(self.data_dir, key)
        entry.update(status="failed", error=reason, chunks=0, updated_at=now_iso())
        self.manifest.put(key, entry)
        summary.failed += 1
        log.warning("could not index %s: %s", key, reason)

    def _check_chroma_matches(self, current: str) -> None:
        """If Chroma lost data (e.g. its volume was deleted), re-index what is missing;
        if it holds chunks of files we no longer know about, delete them."""
        claimed = {key: entry["indexed"][current]["chunks"]
                   for key, entry in self.manifest.snapshot().items()
                   if current in entry.get("indexed", {})}
        if self._service(self.index.count) == sum(claimed.values()):
            return  # the normal case: one cheap call
        for key, chunks in claimed.items():
            if self._service(lambda: self.index.count_source(key)) != chunks:
                entry = self.manifest.get(key)
                entry["indexed"].pop(current, None)
                entry["status"] = "pending"
                self.manifest.put(key, entry)
                log.warning("%s is missing from ChromaDB - it will be indexed again", key)
        for source in self._service(self.index.sources) - set(claimed):
            self._service(lambda: self.index.remove(source, [current]))
            log.warning("deleted leftover chunks of %s from ChromaDB", source)

    @staticmethod
    def _service(fn):
        try:
            return fn()
        except (StoreError, OllamaError) as exc:
            raise _ServiceDown(str(exc)) from exc

    # ------------------------------------------------------------------ status

    def status(self) -> dict:
        current = self.index.collection_name
        files = []
        for key, entry in sorted(self.manifest.snapshot().items()):
            status, chunks = entry.get("status"), entry.get("chunks", 0)
            if status == "ready" and current not in entry.get("indexed", {}):
                # Ready for an earlier EMBED_MODEL only: it still has to be loaded for this one.
                status, chunks = "pending", 0
            files.append({
                "name": key,
                "status": status,
                "method": entry.get("method"),
                "chunks": chunks,
                "size": entry.get("size"),
                "seconds": entry.get("seconds"),
                "error": entry.get("error"),
                "updated_at": entry.get("updated_at"),
            })
        counts = Counter(f["status"] for f in files)
        return {
            "enabled": self._wake is not None and self.disabled_reason is None,
            "disabled_reason": self.disabled_reason,
            "running": self.running,
            "completed_runs": self.completed_runs,
            "interval_sec": self.settings.sync_interval_sec,
            "folder": "data/raw",
            "collection": self.index.collection_name,
            "last_run": asdict(self.last_run) if self.last_run else None,
            "ocr": self.ocr.status() if self.ocr else {"enabled": False, "current": None},
            "totals": {"files": len(files),
                       "chunks": sum(f["chunks"] or 0 for f in files if f["status"] == "ready"),
                       **counts},
            "files": files,
        }

    # ------------------------------------------------------------------ helpers

    def _mark_interrupted_as_pending(self) -> None:
        for key in self.manifest.keys():
            entry = self.manifest.get(key)
            if entry and entry.get("status") == "processing":
                entry["status"] = "pending"
                self.manifest.put(key, entry)

    def _acquire_lock(self) -> bool:
        lock_path = self.manifest_path.parent / ".sync.lock"
        try:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            lock_file = open(lock_path, "w")
        except OSError as exc:
            self.disabled_reason = f"cannot write to {lock_path.parent}: {exc}"
            log.error("knowledge sync disabled - %s", self.disabled_reason)
            return False
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            self.disabled_reason = "another copy of the app is already syncing this folder"
            log.error("knowledge sync disabled - %s", self.disabled_reason)
            return False
        self._lock_file = lock_file
        return True

    def _release_lock(self) -> None:
        if self._lock_file is not None:
            self._lock_file.close()  # closing releases the lock
            self._lock_file = None
