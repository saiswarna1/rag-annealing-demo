"""
Setup check. The app runs in Docker, so run it inside the backend container:

    docker compose exec backend python3 -m backend.check

Verifies that the settings are valid, Ollama is reachable, both models are
installed and actually work, ChromaDB is reachable, and (with OCR on) the OCR
container (rag-ocr) answers. Also says whether annealing runs on the GPU or the CPU.
Exits with code 1 if anything fails.
"""
from __future__ import annotations

import sys

from backend import config, health
from backend.retrieval import gpu


def _line(check: health.Check) -> None:
    print(f"  [{'OK' if check.ok else 'FAIL':^4}] {check.name:<15} {check.detail}")


def _anneal_device(setting: str) -> str:
    if setting == "cpu":
        return "the CPU (ANNEAL_DEVICE=cpu)"
    usable, detail = gpu.status()
    return f"the GPU: {detail}" if usable else f"the CPU - no usable GPU ({detail})"


def main() -> int:
    print("Setup check\n")

    try:
        s = config.load_settings()
    except config.ConfigError as exc:
        _line(health.Check("settings", False, f"{exc} (fix it in .env, then: docker compose up -d)"))
        return 1
    _line(health.Check("settings", True, "all values valid"))
    print(f"{'':9}LLM model        {s.llm_model}")
    print(f"{'':9}Embedding model  {s.embed_model}  (collection {s.collection_name})")
    print(f"{'':9}Retrieval        {s.candidates_n} candidates -> top {s.top_k}")
    print(f"{'':9}Annealing        beta={s.anneal_beta}, reads={s.anneal_reads}, "
          f"steps={s.anneal_steps}, rescale={s.anneal_rescale}")
    print(f"{'':9}Annealing runs on " + _anneal_device(s.anneal_device))
    print(f"{'':9}OCR              " + (
        "on (EasyOCR; " + ("scanned PDFs only" if s.ocr_pdfs == "auto" else "every PDF")
        + f", {s.ocr_pages_per_job} pages at a time, up to {s.ocr_timeout_sec} s each)"
        if s.ocr_enabled else "off (PDFs are read from their text layer)"))

    report = health.quick_checks(s)
    for check in report.checks:
        _line(check)
    if not report.ok:
        print("\nSome checks failed - see the FAIL lines above.")
        return 1

    model_results = health.model_checks(s)
    for check in model_results:
        _line(check)
    if not all(c.ok for c in model_results):
        print("\nSome checks failed - see the FAIL lines above.")
        return 1

    print("\nAll checks passed.")
    print("Note: the first call to each model includes loading it into GPU memory, so it is slower.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
