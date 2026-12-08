"""
Ask a question in the terminal and see both panels' answers:

    docker compose exec backend python3 -m backend.ask "What is the warranty period?"

Both answers are written at the same time (as in the web page); each is
printed when it is finished, with the chunks it used and how long it took.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional, Sequence

from backend import answering, ollama_client, store
from backend.config import ConfigError, load_settings
from backend.retrieval import retriever

TITLES = {"top_k": "LEFT  - traditional top-{k}", "annealing": "RIGHT - quantum-inspired annealing"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m backend.ask",
                                     description="Answer a question with both panels (top-K and annealing).")
    parser.add_argument("question", nargs="+", help="the question (quotes are optional)")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Invalid setting in .env: {exc}")
        return 1
    try:
        result = retriever.compare(settings, " ".join(args.question))
    except (retriever.RetrievalError, ValueError, ollama_client.OllamaError, store.StoreError) as exc:
        print(f"Cannot answer: {exc}")
        return 1

    print(f"Question: {result.question}")
    print(f"LLM {settings.llm_model} is writing both answers...", flush=True)
    events = asyncio.run(_collect(settings, result))
    print(report(result, events))
    failed = [e for name, e in events if name == "error"]
    return 1 if failed else 0


async def _collect(settings, result) -> list[tuple[str, dict]]:
    return [event async for event in answering.stream_answers(settings, result)]


def report(result: retriever.Comparison, events: list[tuple[str, dict]]) -> str:
    k = len(result.top_k.chosen)
    finished = {data["panel"]: (name, data) for name, data in events if name in ("done", "error")}
    lines = []
    for panel in answering.PANELS:
        selection = getattr(result, panel)
        used = ", ".join(f"#{c.rank} {c.source}" + (f" p.{c.page}" if c.page is not None else "")
                         for c in result.chunks(selection))
        lines += ["", "=" * 72, TITLES[panel].format(k=k), f"Chunks: {used}", "-" * 72]
        name, data = finished[panel]
        if name == "error":
            lines.append(f"FAILED: {data['message']}")
            continue
        lines.append(data["answer"].strip() or "(empty answer)")
        t = data["timings_ms"]
        first = "-" if t["first_token"] is None else f"{t['first_token'] / 1000:.1f} s"
        speed = "" if data["tokens_per_sec"] is None else f" at {data['tokens_per_sec']:.0f} tokens/s"
        lines.append("-" * 72)
        lines.append(f"First word after {first} | finished after {t['total'] / 1000:.1f} s | "
                     f"{data['answer_tokens']} tokens{speed} | cites {data['cited'] or 'nothing'}")
        lines += [f"Warning: {w}" for w in data.get("warnings", [])]
    end = next((data for name, data in events if name == "end"), {})
    lines.append("")
    if end.get("ran_in_parallel"):
        lines.append("Both answers were written at the same time.")
    elif end.get("note"):
        lines.append(end["note"])
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
