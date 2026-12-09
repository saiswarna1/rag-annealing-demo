"""
One question -> the chunks each panel will give to the LLM.

Both panels share the first two steps, so the comparison is fair:
  1. embed the question with the embedding model (Ollama)    -> embed_ms
  2. Chroma returns the CANDIDATES_N closest chunks           -> search_ms
Then each panel picks TOP_K of those same candidates:
  left  - top-K:      the TOP_K most similar to the question
  right - annealing:  the set of TOP_K with the lowest E (see scoring.py), found by
                      swap annealing (see annealer.py)
Both sets are scored with the same E, so their energies can be compared directly.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend import ollama_client, store
from backend.config import Settings
from backend.retrieval import annealer, scoring

DUPLICATE_SIMILARITY = scoring.DUPLICATE_SIMILARITY   # reported as near-duplicates (and never both annealed)
SEED = 0                      # fixed, so the same question always gets the same annealing result


class RetrievalError(RuntimeError):
    """The current collection cannot be searched (the message says why and what to do)."""


class NoDocuments(RetrievalError):
    """Nothing has been loaded into the current collection yet."""


@dataclass(frozen=True)
class Candidate:
    id: str
    text: str
    source: str
    page: Optional[int]
    chunk: Optional[int]
    rank: int             # 1 = most similar to the question
    similarity: float     # cosine similarity to the question (raw, not rescaled)


@dataclass(frozen=True)
class Selection:
    method: str                          # "top_k" or "annealing"
    chosen: list[int]                    # indices into Comparison.candidates, most similar first
    duplicate_of: list[Optional[int]]    # per chosen chunk: rank of an earlier chosen near-duplicate
    select_ms: float
    energy: float                        # E of this set (lower = better)
    avg_similarity: float                # chosen chunks vs the question (higher = more on-topic)
    avg_pair_similarity: Optional[float]  # chosen chunks vs each other (lower = more varied)
    max_pair_similarity: Optional[float]
    near_duplicate_pairs: int
    sources: int                         # different files the chunks come from
    hits: Optional[int] = None           # annealing only: runs that ended at this energy
    reads: Optional[int] = None
    device: Optional[str] = None         # annealing only: "gpu" or "cpu"
    device_note: Optional[str] = None    # annealing only: why the GPU was not used (ANNEAL_DEVICE=auto)


@dataclass(frozen=True)
class Comparison:
    question: str
    candidates: list[Candidate]
    top_k: Selection
    annealing: Selection
    embed_ms: float
    search_ms: float
    settings: dict
    # The (r, P) the annealer used, per candidate (for checks and evaluation; not in to_dict).
    r: np.ndarray = field(repr=False, compare=False, default=None)
    s: np.ndarray = field(repr=False, compare=False, default=None)

    def chunks(self, selection: Selection) -> list[Candidate]:
        """The chosen chunks, in the order they go to the LLM (most similar first)."""
        return [self.candidates[i] for i in selection.chosen]

    def to_dict(self) -> dict:
        in_top, in_anneal = set(self.top_k.chosen), set(self.annealing.chosen)
        return {
            "question": self.question,
            "settings": self.settings,
            "timings_ms": {"embed": round(self.embed_ms, 2), "search": round(self.search_ms, 2)},
            "candidates": [
                {**_chunk_dict(c, with_text=False), "in_top_k": i in in_top, "in_annealing": i in in_anneal}
                for i, c in enumerate(self.candidates)
            ],
            "top_k": self._selection_dict(self.top_k),
            "annealing": self._selection_dict(self.annealing),
        }

    def _selection_dict(self, sel: Selection) -> dict:
        body = {
            "method": sel.method,
            "select_ms": round(sel.select_ms, 2),
            "energy": round(sel.energy, 4),
            "stats": {
                "avg_similarity": round(sel.avg_similarity, 4),
                "avg_pair_similarity": _round(sel.avg_pair_similarity),
                "max_pair_similarity": _round(sel.max_pair_similarity),
                "near_duplicate_pairs": sel.near_duplicate_pairs,
                "sources": sel.sources,
            },
            "chunks": [
                {**_chunk_dict(self.candidates[i], with_text=True), "duplicate_of": dup}
                for i, dup in zip(sel.chosen, sel.duplicate_of)
            ],
        }
        if sel.reads is not None:
            body["found_by_runs"] = sel.hits
            body["runs"] = sel.reads
        if sel.device is not None:
            body["device"] = sel.device
            body["device_note"] = sel.device_note
        return body


def compare(settings: Settings, question: str, *, seed: int = SEED) -> Comparison:
    """Run both panels' chunk selection for one question.

    Raises ValueError (empty question), RetrievalError (incl. NoDocuments),
    ollama_client.OllamaError, store.StoreError.
    """
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")

    start = time.perf_counter()
    q = scoring.unit(ollama_client.embed_query(settings, question))
    embed_ms = _ms(start)

    start = time.perf_counter()
    hits = store.nearest(settings, q.tolist(), settings.candidates_n)
    search_ms = _ms(start)
    if not hits.ids:
        raise NoDocuments("no documents are loaded yet - put files in data/raw/ and wait for the "
                          "knowledge sync to finish (see GET /api/knowledge)")

    x = scoring.unit_rows(hits.embeddings)
    if x.shape[1] != q.shape[0]:
        raise RetrievalError(f"stored vectors have {x.shape[1]} numbers but the question has {q.shape[0]} - "
                             f"the collection does not match EMBED_MODEL")
    raw = x @ q
    if not (np.all(np.isfinite(raw)) and np.all(np.isfinite(x))):
        raise RetrievalError("the embedding model returned invalid numbers (NaN or infinity) - "
                             "check EMBED_MODEL, then reload the documents")
    # Chroma already returns them most similar first; sorting again keeps ties and float noise consistent.
    order = np.argsort(-raw, kind="stable")
    x, similarity = x[order], raw[order]
    candidates = [_candidate(hits, int(i), rank, float(similarity[rank - 1]))
                  for rank, i in enumerate(order, start=1)]
    k = min(settings.top_k, len(candidates))

    # Left panel: the k most similar.
    start = time.perf_counter()
    top = np.argsort(-similarity, kind="stable")[:k].tolist()
    top_ms = _ms(start)

    # Right panel: pair similarities, rescaling and annealing all count towards its time.
    # P already contains ANNEAL_BETA (and the copy penalty), so the annealer gets beta=1.
    start = time.perf_counter()
    pair_sim = scoring.pair_similarity(x)
    r, s = scoring.objective_terms(x, q, similarity, pair_sim, settings.anneal_beta, settings.anneal_rescale)
    result = annealer.swap_anneal(r, s, k, beta=1.0, reads=settings.anneal_reads,
                                  steps=settings.anneal_steps, seed=seed, initial=top,
                                  device=settings.anneal_device)
    anneal_ms = _ms(start)

    def selection(method: str, chosen: list[int], ms: float, **extra) -> Selection:
        return _selection(method, chosen, ms, scoring.energy(chosen, r, s, 1.0),
                          similarity, pair_sim, candidates, **extra)

    return Comparison(
        question=question,
        candidates=candidates,
        top_k=selection("top_k", top, top_ms),
        annealing=selection("annealing", result.chosen, anneal_ms, hits=result.hits, reads=result.reads,
                            device=result.device, device_note=result.note),
        embed_ms=embed_ms,
        search_ms=search_ms,
        settings={
            "embed_model": settings.embed_model,
            "candidates_n": settings.candidates_n,
            "top_k": settings.top_k,
            "anneal_beta": settings.anneal_beta,
            "anneal_reads": settings.anneal_reads,
            "anneal_steps": settings.anneal_steps,
            "anneal_rescale": settings.anneal_rescale,
            "anneal_device": settings.anneal_device,
        },
        r=r,
        s=s,
    )


def _candidate(hits: store.Hits, i: int, rank: int, similarity: float) -> Candidate:
    meta = hits.metadatas[i]
    return Candidate(
        id=hits.ids[i],
        text=hits.texts[i] or "",
        source=str(meta.get("source", "?")),
        page=_int_or_none(meta.get("page")),
        chunk=_int_or_none(meta.get("chunk")),
        rank=rank,
        similarity=similarity,
    )


def _selection(method: str, chosen: list[int], ms: float, e: float, similarity: np.ndarray,
               pair_sim: np.ndarray, candidates: list[Candidate],
               hits: Optional[int] = None, reads: Optional[int] = None,
               device: Optional[str] = None, device_note: Optional[str] = None) -> Selection:
    pairs = [float(pair_sim[a, b]) for a, b in itertools.combinations(chosen, 2)]
    duplicate_of: list[Optional[int]] = []
    for pos, i in enumerate(chosen):
        earlier = [j for j in chosen[:pos] if pair_sim[i, j] >= DUPLICATE_SIMILARITY]
        duplicate_of.append(candidates[earlier[0]].rank if earlier else None)
    return Selection(
        method=method,
        chosen=list(chosen),
        duplicate_of=duplicate_of,
        select_ms=ms,
        energy=e,
        avg_similarity=float(np.mean(similarity[chosen])) if chosen else 0.0,
        avg_pair_similarity=float(np.mean(pairs)) if pairs else None,
        max_pair_similarity=max(pairs) if pairs else None,
        near_duplicate_pairs=sum(p >= DUPLICATE_SIMILARITY for p in pairs),
        sources=len({candidates[i].source for i in chosen}),
        hits=hits,
        reads=reads,
        device=device,
        device_note=device_note,
    )


def _chunk_dict(c: Candidate, with_text: bool) -> dict:
    body = {"id": c.id, "rank": c.rank, "similarity": round(c.similarity, 4),
            "source": c.source, "page": c.page, "chunk": c.chunk}
    if with_text:
        body["text"] = c.text
    return body


def _int_or_none(value) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
