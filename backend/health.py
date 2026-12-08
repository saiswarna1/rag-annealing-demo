"""
Health checks shared by the /api/health endpoint and the `backend.check` command.

quick_checks: Ollama reachable, both models installed, ChromaDB reachable,
              and with OCR on: the OCR container (rag-ocr) reachable.
              Cheap, so Docker runs it every 30 s.
model_checks: really uses both models (an embedding + a short answer).
              Slower - it may load the models into GPU memory - so only the
              `backend.check` command runs it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from backend import ocr_client, ollama_client, store
from backend.config import Settings


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    chunks: Optional[int] = None  # None = nothing loaded yet, or Chroma unreachable

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def quick_checks(settings: Settings) -> Report:
    report = Report()

    try:
        installed = ollama_client.installed_models(settings)
        report.checks.append(Check("ollama", True, f"{settings.ollama_base_url} ({len(installed)} models installed)"))
        for name, model in (("llm_model", settings.llm_model), ("embed_model", settings.embed_model)):
            if ollama_client.is_installed(model, installed):
                report.checks.append(Check(name, True, f"{model} installed"))
            else:
                report.checks.append(
                    Check(name, False, f"{model} is not installed in Ollama - on this machine run: ollama pull {model}")
                )
    except ollama_client.OllamaError as exc:
        report.checks.append(Check("ollama", False, str(exc)))

    try:
        store.ping(settings)
        report.chunks = store.chunk_count(settings)
        stored = "no documents loaded yet" if report.chunks is None else f"{report.chunks} chunks"
        report.checks.append(
            Check("chroma", True, f"reachable at {settings.chroma_host}:{settings.chroma_port} ({stored})")
        )
    except store.StoreError as exc:
        report.checks.append(Check("chroma", False, str(exc)))

    if settings.ocr_enabled:
        report.checks += _ocr_checks(settings)
    return report


def _ocr_checks(settings: Settings) -> list[Check]:
    try:
        info = ocr_client.health(settings)
    except ocr_client.OcrServiceError as exc:
        return [Check("ocr", False, str(exc))]
    busy = ", reading a file now" if info.get("busy") else ""
    return [Check("ocr", True, f"EasyOCR at {settings.ocr_url} (languages {','.join(info.get('languages', []))}, "
                               f"{info.get('dpi')} dpi{busy})")]


def model_checks(settings: Settings) -> list[Check]:
    checks: list[Check] = []

    start = time.perf_counter()
    try:
        vector = ollama_client.embed_query(settings, "What is the leave policy for new employees?")
        checks.append(Check("test_embedding", True, f"{len(vector)} numbers in {_ms(start)} ms"))
    except ollama_client.OllamaError as exc:
        checks.append(Check("test_embedding", False, f"{exc} (is EMBED_MODEL an embedding model?)"))

    start = time.perf_counter()
    try:
        reply = ollama_client.chat(settings, [{"role": "user", "content": "Reply with just the word OK."}])
        checks.append(Check("test_answer", True, f"{reply.strip()[:40]!r} in {_ms(start)} ms"))
    except ollama_client.OllamaError as exc:
        checks.append(Check("test_answer", False, f"{exc} (is LLM_MODEL a chat model?)"))

    return checks


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
