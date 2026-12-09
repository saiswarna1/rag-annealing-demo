"""
FastAPI backend (runs in the rag-backend container).

The knowledge sync starts with the backend and stops with it, so documents
are only processed while the app is running.

Endpoints:
    GET  /api/health          quick status of Ollama, the models and ChromaDB
                              (200 = all good, 503 = something is wrong)
    GET  /api/knowledge       every document in data/raw/ and its status
    POST /api/knowledge/sync  "Sync now": check data/raw/ immediately
                              (also retries files that failed)
    POST /api/retrieve        {"question": "..."} -> the chunks each panel picks
                              (top-K and annealing), with scores and timings
    POST /api/ask             {"question": "..."} -> the same, then both panels'
                              answers written at the same time, streamed as
                              server-sent events (see backend/answering.py)
    GET  /docs                interactive API page (built into FastAPI)
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints

from backend import answering, health, ollama_client, store
from backend.config import ConfigError, get_settings
from backend.knowledge.sync import KnowledgeSync
from backend.retrieval import gpu, retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s")
log = logging.getLogger("rag")

# Keep the log readable: hide every single call to Ollama/Chroma/the OCR container,
# and the health-check requests Docker makes every 30 s. Problems are still logged.
for noisy in ("httpx", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


class _HideHealthChecks(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/health" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_HideHealthChecks())


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        settings = get_settings()
    except ConfigError as exc:
        log.error("Invalid setting in .env: %s  ->  fix it, then run: docker compose up -d", exc)
        raise

    log.info("LLM model: %s | embedding model: %s | collection: %s",
             settings.llm_model, settings.embed_model, settings.collection_name)
    report = await asyncio.to_thread(health.quick_checks, settings)
    for check in report.checks:
        (log.info if check.ok else log.error)("%-11s %s %s", check.name, "OK  " if check.ok else "FAIL", check.detail)
    if not report.ok:
        log.error("Starting anyway - /api/health will report the problem until it is fixed.")

    if settings.anneal_device == "auto":   # start CUDA and compile now, not on the first question
        usable, detail = await asyncio.to_thread(gpu.status)
        log.info("Annealing runs on the %s", f"GPU: {detail}" if usable else f"CPU (no usable GPU: {detail})")
    else:
        log.info("Annealing runs on the CPU (ANNEAL_DEVICE=cpu)")

    sync = KnowledgeSync(settings)
    app.state.sync = sync
    sync_task = asyncio.create_task(sync.run_forever(), name="knowledge-sync")
    yield

    # Shutdown: let the current batch finish, then stop (the rest is picked up at next start).
    sync.stop()
    try:
        await asyncio.wait_for(sync_task, timeout=20)
    except asyncio.TimeoutError:
        sync_task.cancel()


app = FastAPI(title="RAG-Optimisation", lifespan=lifespan)


@app.get("/api/health")
def api_health() -> JSONResponse:
    settings = get_settings()
    report = health.quick_checks(settings)
    body = {
        "status": "ok" if report.ok else "error",
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "collection": settings.collection_name,
        "chunks": report.chunks,
        "checks": [asdict(c) for c in report.checks],
    }
    return JSONResponse(body, status_code=200 if report.ok else 503)


@app.get("/api/knowledge")
def api_knowledge(request: Request) -> dict:
    return request.app.state.sync.status()


@app.post("/api/knowledge/sync", status_code=202)
async def api_knowledge_sync(request: Request) -> JSONResponse:
    sync: KnowledgeSync = request.app.state.sync
    busy = sync.running
    # The requested run is the next one; if a run is in progress, it is the one after that.
    done_when = sync.completed_runs + (2 if busy else 1)
    if not sync.request_sync(retry_failed=True):
        reason = sync.disabled_reason or "the sync is not running"
        return JSONResponse({"message": f"Sync is disabled: {reason}"}, status_code=409)
    message = "Sync will run again right after the current run" if busy else "Sync started"
    return JSONResponse({"message": message, "done_when_completed_runs": done_when}, status_code=202)


class QuestionRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def _compare(question: str) -> retriever.Comparison | JSONResponse:
    """Both panels' chunks, or the error response (409 = nothing to search yet, 503 = Ollama or ChromaDB is down)."""
    try:
        return retriever.compare(get_settings(), question)
    except retriever.RetrievalError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except (ollama_client.OllamaError, store.StoreError) as exc:
        return JSONResponse({"message": str(exc)}, status_code=503)


@app.post("/api/retrieve")
def api_retrieve(body: QuestionRequest) -> JSONResponse:
    """The chunks each panel would give the LLM for this question (no answer is written).
    409 = nothing to search yet, 503 = Ollama or ChromaDB is down."""
    result = _compare(body.question)
    return result if isinstance(result, JSONResponse) else JSONResponse(result.to_dict())


@app.post("/api/ask", response_model=None)
async def api_ask(body: QuestionRequest) -> StreamingResponse | JSONResponse:
    """Both panels' answers, streamed as server-sent events (see backend/answering.py).
    Problems found before any answer starts give 409 / 503 like /api/retrieve;
    a panel whose answer fails later gets an "error" event instead of "done"."""
    result = await asyncio.to_thread(_compare, body.question)
    if isinstance(result, JSONResponse):
        return result
    events = answering.stream_answers(get_settings(), result)
    return StreamingResponse(_server_sent(events), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _server_sent(events):
    async for name, data in events:
        yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
