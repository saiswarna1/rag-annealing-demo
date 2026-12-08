"""
Talks to the OCR container (rag-ocr, code in ocr_service/): EasyOCR on the CPU.

One plain HTTP call per batch of pages: the file goes in, the text of each page
comes back. No job queue and no file storage in between.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx

from backend.config import Settings


class OcrServiceError(RuntimeError):
    """The OCR container is unreachable or crashed. Not the file's fault: it waits and is tried again."""


class OcrFileError(Exception):
    """The OCR container could not read this file (damaged, password-protected, ...)."""


def health(settings: Settings) -> dict:
    """{"ok": true, "languages": [...], "dpi": 300, "busy": false}"""
    try:
        response = httpx.get(f"{settings.ocr_url}/health", timeout=10)
        response.raise_for_status()
        info = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OcrServiceError(f"cannot reach the OCR container at {settings.ocr_url} - "
                              f"is rag-ocr running? (docker compose up -d)") from exc
    if not info.get("ok"):
        raise OcrServiceError("the OCR container is still starting")
    return info


def read_pages(settings: Settings, path: Path, first: Optional[int] = None,
               last: Optional[int] = None) -> list[str]:
    """The text of pages first..last of this PDF or image (None = the whole file)."""
    params = {"name": path.name}
    if first:
        params.update(first=first, last=last)
    try:
        response = httpx.post(f"{settings.ocr_url}/ocr", params=params, content=path.read_bytes(),
                              timeout=httpx.Timeout(settings.ocr_timeout_sec, connect=10))
    except httpx.TimeoutException as exc:
        raise OcrFileError(f"OCR took longer than OCR_TIMEOUT_SEC ({settings.ocr_timeout_sec} s) - "
                           "for very large pages raise it in .env, then: docker compose up -d") from exc
    except httpx.HTTPError as exc:
        raise OcrServiceError(f"lost the connection to the OCR container ({exc.__class__.__name__}) - "
                              "details: docker compose logs ocr") from exc
    if response.status_code == 422:
        raise OcrFileError(_detail(response))
    if response.status_code != 200:
        raise OcrServiceError(f"the OCR container answered HTTP {response.status_code}: {_detail(response)}")
    return response.json()["pages"]


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return detail if isinstance(detail, str) else response.text[:200]
