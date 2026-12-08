"""
Both panels' answers, written by the LLM at the same time and sent piece by piece.

Fair test: both panels use the same model, settings, seed and instructions.
The only difference is the chunks each panel picked (see retrieval/retriever.py).

stream_answers() yields (event, data) pairs, in this order:
    retrieval   once: the question, both panels' chunks, stats and timings
                (the same body as POST /api/retrieve, plus llm_model)
    thinking    once per panel, only for models that think before answering (gpt-oss, qwen3):
                {"panel"} - the answer has not started yet, the model is thinking
    token       many: {"panel": "top_k" | "annealing", "text": "next piece of the answer"}
    done        once per panel: the full answer, which passages it cites, timings, token counts
    error       instead of "done" when that panel's answer failed: {"panel", "message"}
    end         once, last: total time and whether both answers were written at the same time

POST /api/ask sends these as server-sent events; `python3 -m backend.ask` prints them.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import AsyncIterator, Optional

from backend import ollama_client
from backend.config import Settings
from backend.retrieval.retriever import Candidate, Comparison

log = logging.getLogger("rag.answer")

PANELS = ("top_k", "annealing")
MAX_ANSWER_TOKENS = 2048      # thinking + answer; longer is cut off (and the answer says so)
SEED = 0                      # same question + same chunks -> same answer

SYSTEM_PROMPT = (
    "You are a helpful assistant for product documents. Answer the user's question using the "
    "numbered passages. Use everything in the passages that is relevant, even if it only partly "
    "answers the question. After each sentence, cite the passages it is based on, like [1] or [2][3]. "
    "Do not add facts that are not in the passages. If none of the passages is related to the "
    "question, reply only: \"The provided documents do not answer this.\" Answer in English."
)
NO_ANSWER = "The provided documents do not answer this."

SEQUENTIAL_NOTE = ("The two answers were written one after the other, so the second panel "
                   "waited. To write both at the same time, set OLLAMA_NUM_PARALLEL=2 for Ollama.")

# [1] - and 【1】 or 【1†L3】, which gpt-oss sometimes writes instead
_CITATION = re.compile(r"\[(\d+)\]|【(\d+)[^】]*】")


def build_messages(question: str, chunks: list[Candidate]) -> list[dict]:
    """The prompt for one panel: the instructions, then its passages numbered [1]..[k], then the question."""
    passages = []
    for number, chunk in enumerate(chunks, start=1):
        where = chunk.source + (f", page {chunk.page}" if chunk.page is not None else "")
        passages.append(f"[{number}] {where}\n{chunk.text.strip()}")
    user = "Passages:\n\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def cited(answer: str, passages: int) -> list[int]:
    """Passage numbers the answer refers to, e.g. "... [1][3]" -> [1, 3] (unknown numbers ignored)."""
    numbers = {int(a or b) for a, b in _CITATION.findall(answer)}
    return sorted(n for n in numbers if 1 <= n <= passages)


async def stream_answers(settings: Settings, comparison: Comparison) -> AsyncIterator[tuple[str, dict]]:
    """Write both answers at once. If the caller stops reading, both answers are stopped."""
    yield "retrieval", {**comparison.to_dict(), "llm_model": settings.llm_model}

    queue: asyncio.Queue = asyncio.Queue()
    timeline: dict[str, dict] = {}
    start = time.perf_counter()
    tasks = []
    for panel in PANELS:
        chunks = comparison.chunks(getattr(comparison, panel))
        messages = build_messages(comparison.question, chunks)
        tasks.append(asyncio.create_task(
            _answer(settings, panel, messages, len(chunks), queue, start, timeline),
            name=f"answer-{panel}"))

    finished = False
    try:
        remaining = len(tasks)
        while remaining:
            event, data = await queue.get()
            if event in ("done", "error"):
                remaining -= 1
            yield event, data
        end = {"llm_ms": round(_ms(start), 1), "ran_in_parallel": _overlapped(timeline)}
        if end["ran_in_parallel"] is False:
            end["note"] = SEQUENTIAL_NOTE
        finished = True
        yield "end", end
    finally:
        # Reached early when the user left: closing the connections makes Ollama stop.
        for task in tasks:
            task.cancel()
        if not finished:
            log.info("Question %r: stopped both answers (the page was closed)", comparison.question[:60])


async def _answer(settings: Settings, panel: str, messages: list[dict], passages: int,
                  queue: asyncio.Queue, start: float, timeline: dict) -> None:
    pieces: list[str] = []
    first: Optional[float] = None
    thought = False
    final = None
    try:
        async for part in ollama_client.chat_stream(settings, messages, max_tokens=MAX_ANSWER_TOKENS, seed=SEED):
            text = part.message.content if part.message else ""
            if not thought and part.message and part.message.thinking:
                thought = True
                queue.put_nowait(("thinking", {"panel": panel}))
            if text:
                if first is None:
                    first = _ms(start)
                pieces.append(text)
                queue.put_nowait(("token", {"panel": panel, "text": text}))
            if part.done:
                final = part
    except ollama_client.OllamaError as exc:
        queue.put_nowait(("error", {"panel": panel, "message": str(exc)}))
        return
    except Exception as exc:   # never leave a panel waiting forever
        log.exception("Answer for the %s panel failed", panel)
        queue.put_nowait(("error", {"panel": panel, "message": f"unexpected error: {exc}"}))
        return

    total = _ms(start)
    timeline[panel] = {"first": first, "total": total}
    answer = "".join(pieces)
    queue.put_nowait(("done", _done(settings, panel, answer, passages, first, total, final)))


def _done(settings: Settings, panel: str, answer: str, passages: int,
          first: Optional[float], total: float, final) -> dict:
    prompt_tokens = getattr(final, "prompt_eval_count", None)
    answer_tokens = getattr(final, "eval_count", None)
    generate_ns = getattr(final, "eval_duration", None)
    body = {
        "panel": panel,
        "answer": answer,
        "cited": cited(answer, passages),
        "says_no_answer": NO_ANSWER.lower().rstrip(".") in answer.lower(),
        "timings_ms": {
            "first_token": _round(first),          # from the start of both answers (includes any waiting)
            "total": round(total, 1),
            # Ollama's own numbers: these do not include waiting for the other panel.
            "ollama_wait": _ns_to_ms(getattr(final, "load_duration", None)),
            "prompt": _ns_to_ms(getattr(final, "prompt_eval_duration", None)),
            "generate": _ns_to_ms(generate_ns),
        },
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "tokens_per_sec": (round(answer_tokens / (generate_ns / 1e9), 1)
                           if answer_tokens and generate_ns else None),
        "stopped_because": getattr(final, "done_reason", None),
    }
    warnings = []
    if final is None:
        warnings.append("the answer ended early (Ollama sent no final summary)")
    elif body["stopped_because"] == "length":
        warnings.append(f"the answer was cut off at {MAX_ANSWER_TOKENS} tokens")
    if prompt_tokens and answer_tokens and prompt_tokens + answer_tokens >= settings.llm_num_ctx:
        warnings.append("the text did not fit in LLM_NUM_CTX, so part of it was dropped - raise LLM_NUM_CTX")
    if warnings:
        body["warnings"] = warnings
    return body


def _overlapped(timeline: dict) -> Optional[bool]:
    """True if both answers were being written at the same moment (None if one failed)."""
    if len(timeline) < 2 or any(t["first"] is None for t in timeline.values()):
        return None
    a, b = (timeline[p] for p in PANELS)
    return a["first"] < b["total"] and b["first"] < a["total"]


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _ns_to_ms(value: Optional[int]) -> Optional[float]:
    return None if value is None else round(value / 1e6, 1)


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 1)
