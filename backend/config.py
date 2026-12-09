"""
All settings come from the .env file in the project folder.

In Docker, docker-compose passes .env into the containers as environment
variables. After editing .env run `docker compose up -d` (a plain
`restart` does NOT re-read .env).

When running on the host (tests, scripts), values in the .env file win over
shell environment variables, so the file is always the single place to look.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class ConfigError(ValueError):
    """A setting in .env is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_base_url: str
    llm_model: str
    embed_model: str
    embed_query_prefix: str
    embed_doc_prefix: str
    embed_on_cpu: bool            # embedding model on the CPU, so the LLM keeps the whole GPU
    llm_temperature: float
    llm_num_ctx: int
    llm_think: str                # "" = model default | low/medium/high | true/false
    # ChromaDB (its own container)
    chroma_host: str
    chroma_port: int
    # Chunking
    chunk_size_chars: int
    chunk_overlap_chars: int
    # Retrieval
    candidates_n: int
    top_k: int
    # Annealing
    anneal_beta: float
    anneal_reads: int
    anneal_steps: int
    anneal_rescale: bool
    anneal_device: str             # "auto": NVIDIA GPU if one works, else CPU | "cpu": always CPU
    # Knowledge sync
    sync_interval_sec: int
    # OCR (EasyOCR in its own container, rag-ocr)
    ocr_enabled: bool
    ocr_url: str
    ocr_pdfs: str                  # "auto": only scanned PDFs go to OCR | "always": every PDF
    ocr_pages_per_job: int         # long PDFs are sent to OCR this many pages at a time
    ocr_timeout_sec: int           # longest one batch of pages may take

    @property
    def data_dir(self) -> Path:
        """data/ in the project folder (mounted into the backend container as /app/data)."""
        return PROJECT_ROOT / "data"

    @property
    def collection_name(self) -> str:
        """One Chroma collection per embedding model, so switching models never mixes vectors.

        Example: nomic-embed-text:v1.5 -> docs-nomic-embed-text-v1-5-<hash>
        The short hash keeps names unique even if two model names clean up the same way.
        """
        readable = re.sub(r"[^A-Za-z0-9]+", "-", self.embed_model).strip("-")[:40]
        digest = hashlib.sha1(self.embed_model.encode()).hexdigest()[:8]
        return f"docs-{readable}-{digest}"


def load_settings(values: Optional[Mapping[str, Optional[str]]] = None) -> Settings:
    """Build Settings from `values`, or from .env (falling back to the shell environment)."""
    if values is None:
        values = {**os.environ, **dotenv_values(ENV_FILE)}
    v = _Reader(values)

    settings = Settings(
        ollama_base_url=v.text("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/"),
        llm_model=v.text("LLM_MODEL"),
        embed_model=v.text("EMBED_MODEL"),
        embed_query_prefix=v.text("EMBED_QUERY_PREFIX", "", allow_empty=True),
        embed_doc_prefix=v.text("EMBED_DOC_PREFIX", "", allow_empty=True),
        embed_on_cpu=v.flag("EMBED_ON_CPU", False),
        llm_temperature=v.number("LLM_TEMPERATURE", 0.1, minimum=0),
        llm_num_ctx=v.whole("LLM_NUM_CTX", 8192, minimum=512),
        llm_think=v.text("LLM_THINK", "", allow_empty=True).strip().lower(),
        chroma_host=v.text("CHROMA_HOST", "chroma"),
        chroma_port=v.whole("CHROMA_PORT", 8000, minimum=1),
        chunk_size_chars=v.whole("CHUNK_SIZE_CHARS", 2000, minimum=100),
        chunk_overlap_chars=v.whole("CHUNK_OVERLAP_CHARS", 200, minimum=0),
        candidates_n=v.whole("CANDIDATES_N", 30, minimum=1),
        top_k=v.whole("TOP_K", 5, minimum=1),
        anneal_beta=v.number("ANNEAL_BETA", 0.5, minimum=0),
        anneal_reads=v.whole("ANNEAL_READS", 20, minimum=1),
        anneal_steps=v.whole("ANNEAL_STEPS", 1000, minimum=1),
        anneal_rescale=v.flag("ANNEAL_RESCALE", True),
        anneal_device=v.text("ANNEAL_DEVICE", "auto").lower(),
        sync_interval_sec=v.whole("SYNC_INTERVAL_SEC", 30, minimum=5),
        ocr_enabled=v.flag("OCR_ENABLED", False),
        ocr_url=v.text("OCR_URL", "http://ocr:8000").rstrip("/"),
        ocr_pdfs=v.text("OCR_PDFS", "auto").lower(),
        ocr_pages_per_job=v.whole("OCR_PAGES_PER_JOB", 5, minimum=1),
        ocr_timeout_sec=v.whole("OCR_TIMEOUT_SEC", 600, minimum=60),
    )

    for key, url in (("OLLAMA_BASE_URL", settings.ollama_base_url), ("OCR_URL", settings.ocr_url)):
        if not url.startswith(("http://", "https://")):
            raise ConfigError(f"{key} must start with http:// or https://, got {url!r}")
    if settings.chroma_port > 65535:
        raise ConfigError(f"CHROMA_PORT must be at most 65535, got {settings.chroma_port}")
    if settings.llm_think not in ("", "low", "medium", "high", "true", "false"):
        raise ConfigError(f"LLM_THINK must be empty, low, medium, high, true or false, got {settings.llm_think!r}")
    if settings.anneal_device not in ("auto", "cpu"):
        raise ConfigError(f"ANNEAL_DEVICE must be auto or cpu, got {settings.anneal_device!r}")
    if settings.ocr_pdfs not in ("auto", "always"):
        raise ConfigError(f"OCR_PDFS must be auto or always, got {settings.ocr_pdfs!r}")
    if settings.chunk_overlap_chars >= settings.chunk_size_chars:
        raise ConfigError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_SIZE_CHARS")
    if settings.top_k > settings.candidates_n:
        raise ConfigError(f"TOP_K ({settings.top_k}) cannot be larger than CANDIDATES_N ({settings.candidates_n})")
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for the running app (read once; `docker compose up -d` picks up .env changes)."""
    return load_settings()


class _Reader:
    """Reads and validates raw string values, with error messages that name the setting."""

    def __init__(self, values: Mapping[str, Optional[str]]):
        self._values = values

    def _raw(self, key: str) -> Optional[str]:
        return self._values.get(key)

    def text(self, key: str, default: Optional[str] = None, allow_empty: bool = False) -> str:
        raw = self._raw(key)
        if raw is None or (raw.strip() == "" and not allow_empty):
            if default is None:
                raise ConfigError(f"{key} is missing - set it in {ENV_FILE.name}")
            return default
        return raw if allow_empty else raw.strip()

    def whole(self, key: str, default: int, minimum: int) -> int:
        raw = self._raw(key)
        if raw is None or raw.strip() == "":
            return default
        try:
            value = int(raw.strip())
        except ValueError:
            raise ConfigError(f"{key} must be a whole number, got {raw!r}") from None
        if value < minimum:
            raise ConfigError(f"{key} must be at least {minimum}, got {value}")
        return value

    def number(self, key: str, default: float, minimum: float) -> float:
        raw = self._raw(key)
        if raw is None or raw.strip() == "":
            return default
        try:
            value = float(raw.strip())
        except ValueError:
            raise ConfigError(f"{key} must be a number, got {raw!r}") from None
        if not math.isfinite(value):
            raise ConfigError(f"{key} must be a normal number, got {raw!r}")
        if value < minimum:
            raise ConfigError(f"{key} must be at least {minimum}, got {value}")
        return value

    def flag(self, key: str, default: bool) -> bool:
        raw = self._raw(key)
        if raw is None or raw.strip() == "":
            return default
        lowered = raw.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
        raise ConfigError(f"{key} must be true or false, got {raw!r}")
