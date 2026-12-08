"""
Scores used to choose chunks.

The annealing panel looks for the set of exactly K chunks with the lowest

    E = - sum of r_i over the chosen chunks          (relevance: be on-topic)
        + sum of P_ij over every chosen pair         (penalty: don't repeat yourself)

with  P_ij = ANNEAL_BETA * S_ij,  or DUPLICATE_PENALTY if chunks i and j are copies.

With ANNEAL_RESCALE=true (the default, tested on the 7 test PDFs):
  r_i   cosine similarity question <-> chunk, min-max rescaled to 0..1 across the
        candidates of this question (nomic puts everything at 0.5-0.8, so raw
        values barely separate good from bad).
  S_ij  how much chunks i and j repeat each other BEYOND the topic of the question:
        both chunks are compared after removing their part along the question
        vector (two on-topic chunks are naturally similar - that is not
        repetition), and only the REDUNDANCY_QUANTILE most similar pairs count,
        rescaled to 0..1.
  Copies (raw similarity >= DUPLICATE_SIMILARITY, e.g. the same page in two
  versions of a brochure) are never chosen together: a copy adds no information.

In a 16-question test with relevance labels (3 independent judges), this
version gave the LLM more useful distinct chunks than top-K in 7 questions and
fewer in none. The earlier version (raw similarity, median threshold,
ANNEAL_BETA=1.0) often dropped the most relevant chunk.

With ANNEAL_RESCALE=false the raw cosine values are used for r and S (no
rescaling, no residual; copies are still never chosen together).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

_EPS = 1e-12
REDUNDANCY_QUANTILE = 0.9     # only the 10% most similar pairs count as repetition
DUPLICATE_SIMILARITY = 0.95   # chunks at least this similar are copies of each other
DUPLICATE_PENALTY = 10.0      # far more than any relevance gain (r is at most 1)


def unit(vector: Sequence[float]) -> np.ndarray:
    """The vector scaled to length 1 (a zero vector stays zero)."""
    v = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def unit_rows(matrix) -> np.ndarray:
    """Every row scaled to length 1 (zero rows stay zero)."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D array of vectors, got shape {m.shape}")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def pair_similarity(unit_vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity of every pair of (unit) vectors; the diagonal is 0."""
    s = unit_vectors @ unit_vectors.T
    np.fill_diagonal(s, 0.0)
    return s


def residual_pair_similarity(unit_vectors: np.ndarray, question: np.ndarray) -> np.ndarray:
    """Pair similarity after removing each chunk's part along the question vector,
    i.e. how similar two chunks are apart from both being about the question."""
    q = unit(question)
    rest = unit_vectors - np.outer(unit_vectors @ q, q)
    return pair_similarity(unit_rows(rest))


def rescale_relevance(similarity: np.ndarray) -> np.ndarray:
    """Min-max to 0..1: the best candidate gets 1, the worst 0.
    If all candidates are equally similar, all get 1."""
    sim = np.asarray(similarity, dtype=float)
    if sim.size == 0:
        return sim.copy()
    lo, hi = sim.min(), sim.max()
    if hi - lo < _EPS:
        return np.ones_like(sim)
    return (sim - lo) / (hi - lo)


def rescale_redundancy(pair_sim: np.ndarray, quantile: float = REDUNDANCY_QUANTILE) -> np.ndarray:
    """Only pairs above the given quantile of all pairs count; the most similar pair counts 1.
    All zeros if there are fewer than 2 chunks or no pair stands out."""
    s = np.asarray(pair_sim, dtype=float)
    n = len(s)
    out = np.zeros_like(s)
    if n < 2:
        return out
    upper = s[np.triu_indices(n, 1)]
    tau, top = float(np.quantile(upper, quantile)), float(upper.max())
    if top - tau < _EPS:
        return out
    out = np.clip((s - tau) / (top - tau), 0.0, None)
    np.fill_diagonal(out, 0.0)
    return out


def objective_terms(unit_vectors: np.ndarray, question: np.ndarray, similarity: np.ndarray,
                    pair_sim: np.ndarray, beta: float, rescale: bool) -> tuple[np.ndarray, np.ndarray]:
    """(r, P) for E (see the top of this file). `pair_sim` is the raw pair similarity."""
    if rescale:
        r = rescale_relevance(similarity)
        penalty = beta * rescale_redundancy(residual_pair_similarity(unit_vectors, question))
    else:
        r = np.asarray(similarity, dtype=float).copy()
        penalty = beta * np.asarray(pair_sim, dtype=float)
    penalty = np.where(np.asarray(pair_sim) >= DUPLICATE_SIMILARITY, DUPLICATE_PENALTY, penalty)
    np.fill_diagonal(penalty, 0.0)
    return r, penalty


def energy(chosen: Sequence[int], r: np.ndarray, s: np.ndarray, beta: float) -> float:
    """-sum r + beta * sum of s over chosen pairs (lower = better). `s` must have a zero diagonal.
    The retriever passes the full penalty P as `s` with beta=1."""
    idx = np.asarray(list(chosen), dtype=int)
    if idx.size == 0:
        return 0.0
    return float(-r[idx].sum() + beta * s[np.ix_(idx, idx)].sum() / 2.0)
