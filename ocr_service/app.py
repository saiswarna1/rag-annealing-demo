"""
rag-ocr: a small web service around the OCR engine (ocr_engine.py).
Only the backend talks to it, over the Docker network "ocr" (no internet).

    GET  /health                            {"ok": true, "languages": ["en"], "dpi": 300, "busy": false}
    POST /ocr?name=scan.pdf&first=1&last=5  body = the file itself
         200 {"pages": ["text of page 1", ...], "first": 1, "last": 5, "page_count": 12, "seconds": 41.2}
         422 {"detail": "..."}   the file cannot be read (damaged, password-protected, ...)

first/last are optional (default: the whole file). One file is OCR'd at a time;
a second request waits until the first one is finished.

Settings (environment, set in docker-compose.yml from .env):
    OCR_LANGUAGES  e.g. "en" or "ja,en" (models for en and ja are in the image)
    OCR_DPI        how detailed PDF pages are rendered before OCR (default 300)
    OCR_THREADS    CPU threads EasyOCR may use (default 8)
"""
from __future__ import annotations

import logging
import os
import threading
import time
import warnings
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from ocr_engine import FileError, OcrEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s [ocr] %(message)s")
log = logging.getLogger("ocr")
logging.getLogger("uvicorn.access").addFilter(lambda r: "/health" not in r.getMessage())
# EasyOCR shrinks its model for the CPU with a PyTorch function that prints a "deprecated" warning. Harmless.
warnings.filterwarnings("ignore", message=r".*quantize.*deprecated")

LANGUAGES = [code.strip() for code in os.environ.get("OCR_LANGUAGES", "en").split(",") if code.strip()]
DPI = int(os.environ.get("OCR_DPI", "300"))
THREADS = int(os.environ.get("OCR_THREADS", "8"))
MODEL_DIR = os.environ.get("OCR_MODEL_DIR", "/models/model")

_engine: Optional[OcrEngine] = None
_one_at_a_time = threading.Lock()
_busy_with: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    torch.set_num_threads(THREADS)
    started = time.perf_counter()
    _engine = OcrEngine(LANGUAGES, DPI, MODEL_DIR)
    log.info("EasyOCR ready (languages %s, %d dpi, %d CPU threads) in %.1f s",
             ",".join(LANGUAGES), DPI, THREADS, time.perf_counter() - started)
    yield


app = FastAPI(title="rag-ocr", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"ok": _engine is not None, "languages": LANGUAGES, "dpi": DPI, "busy": _busy_with is not None}


@app.post("/ocr")
async def ocr(request: Request, name: str = Query(..., min_length=1),
              first: Optional[int] = Query(None, ge=1), last: Optional[int] = Query(None, ge=1)) -> dict:
    data = await request.body()
    if not data:
        raise HTTPException(422, "the file is empty")
    return await run_in_threadpool(_read, data, name, first, last)


def _read(data: bytes, name: str, first: Optional[int], last: Optional[int]) -> dict:
    global _busy_with
    with _one_at_a_time:
        _busy_with = name
        started = time.perf_counter()
        try:
            pages, page_count = _engine.read(data, name, first, last)
        except FileError as exc:
            log.warning("cannot read %s: %s", name, exc)
            raise HTTPException(422, str(exc)) from exc
        finally:
            _busy_with = None
    seconds = round(time.perf_counter() - started, 1)
    first = first or 1
    log.info("%s: pages %d-%d of %d in %.1f s (%d characters)",
             name, first, first + len(pages) - 1, page_count, seconds, sum(len(p) for p in pages))
    return {"pages": pages, "first": first, "last": first + len(pages) - 1,
            "page_count": page_count, "seconds": seconds}
