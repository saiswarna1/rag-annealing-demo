"""
Compare the two panels for one question, in the terminal:

    docker compose exec backend python3 -m backend.compare "What is the warranty period?"
    docker compose exec backend python3 -m backend.compare --exact "What is the warranty period?"

Shows which chunks top-K and annealing would give the LLM, which of them are
near-duplicates, and how long each step took. No answer is written yet.
--exact also checks every possible set, to show whether annealing found the
true best one (fine for the default 30 candidates / top 5; too slow for big values).
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from backend import ollama_client, store
from backend.config import ConfigError, load_settings
from backend.retrieval import annealer, retriever

SNIPPET = 48


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m backend.compare",
                                     description="Show the chunks top-K and annealing pick for a question.")
    parser.add_argument("question", nargs="+", help="the question (quotes are optional)")
    parser.add_argument("--exact", action="store_true",
                        help="also check every possible set, to see if annealing found the true best one")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Invalid setting in .env: {exc}")
        return 1
    try:
        result = retriever.compare(settings, " ".join(args.question))
    except (retriever.RetrievalError, ValueError, ollama_client.OllamaError, store.StoreError) as exc:
        print(f"Cannot compare: {exc}")
        return 1

    print(report(result))
    if args.exact:
        print(exact_check(result))
    return 0


def report(result: retriever.Comparison) -> str:
    s = result.settings
    k = len(result.top_k.chosen)
    lines = [
        f"Question: {result.question}",
        f"Embedding model {s['embed_model']}: {len(result.candidates)} candidates -> {k} chunks "
        f"(ANNEAL_BETA {s['anneal_beta']}, rescale {'on' if s['anneal_rescale'] else 'off'})",
        f"Shared steps: embed question {result.embed_ms:.0f} ms, Chroma search {result.search_ms:.0f} ms",
        "",
    ]
    lines += _panel(result, result.top_k, f"LEFT  - traditional top-{k}", "")
    lines.append("")
    a = result.annealing
    lines += _panel(result, a, "RIGHT - quantum-inspired annealing",
                    f", best set found by {a.hits} of {a.reads} runs, on the {device_text(a)}")
    lines += ["", "Energy: lower = better mix of on-topic and non-repeating chunks."]
    return "\n".join(lines)


def device_text(selection: retriever.Selection) -> str:
    """'GPU', 'CPU', or 'CPU (GPU not used: <why>)'."""
    text = (selection.device or "cpu").upper()
    return f"{text} (GPU not used: {selection.device_note})" if selection.device_note else text


def exact_check(result: retriever.Comparison) -> str:
    k = len(result.annealing.chosen)
    try:   # result.s already includes ANNEAL_BETA, as in the annealer
        best, best_e, checked = annealer.brute_force(result.r, result.s, k, beta=1.0)
    except ValueError as exc:
        return f"\nExact check skipped: {exc}"
    found = abs(best_e - result.annealing.energy) <= annealer.TIE
    verdict = ("annealing found the true best set" if found
               else f"annealing did NOT find it (true best energy {best_e:+.3f}, "
                    f"ranks {[result.candidates[i].rank for i in best]})")
    return f"\nExact check of all {checked:,} possible sets: {verdict}."


def _panel(result: retriever.Comparison, sel: retriever.Selection, title: str, extra: str) -> list[str]:
    lines = [f"{title}   (picked in {sel.select_ms:.2f} ms{extra})"]
    for chunk, dup in zip(result.chunks(sel), sel.duplicate_of):
        where = chunk.source + (f" p.{chunk.page}" if chunk.page is not None else "")
        snippet = " ".join(chunk.text.split())
        snippet = snippet[:SNIPPET - 3] + "..." if len(snippet) > SNIPPET else snippet
        mark = f"   <- near-duplicate of #{dup}" if dup is not None else ""
        lines.append(f"  #{chunk.rank:<3} sim {chunk.similarity:.3f}  {where:<40.40} {snippet!r}{mark}")
    pair = "-" if sel.avg_pair_similarity is None else f"{sel.avg_pair_similarity:.3f}"
    lines.append(f"  near-duplicate pairs {sel.near_duplicate_pairs} | files {sel.sources} | "
                 f"avg similarity to question {sel.avg_similarity:.3f} | "
                 f"avg similarity between chunks {pair} | energy {sel.energy:+.3f}")
    return lines


if __name__ == "__main__":
    sys.exit(main())
