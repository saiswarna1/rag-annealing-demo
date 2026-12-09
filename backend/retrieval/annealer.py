"""
Simulated annealing that always keeps exactly K chunks chosen ("quantum-inspired":
it runs on a normal GPU or CPU; swap moves are not something real quantum annealers can do).

Where it runs (ANNEAL_DEVICE in .env):
  auto  on the NVIDIA GPU if one works (see gpu.py), otherwise on the CPU.
        If the GPU fails in the middle of a question, that question is redone on the CPU.
  cpu   always on the CPU (numpy).
Both give the SAME result: the GPU gets the same random numbers as the CPU (see gpu.py).
The result says which one ran (AnnealResult.device) and, after a fallback, why (.note).

Each step proposes swapping one chosen chunk for one not chosen. Better sets are
always accepted; worse ones sometimes, with a chance that shrinks as the
"temperature" falls from T_START to T_END, so early steps explore and late steps
settle. ANNEAL_READS independent runs go side by side (vectorised with numpy, or one GPU
thread each); the best set any run has seen wins.

Why swaps and not the usual "flip one chunk in or out" + penalty (sum x - K)^2:
in the Phase 1 benchmark, the dwave-samplers SA and OpenJij SQA samplers with that
penalty never found the true best set (the penalty blocks the moves needed to
trade one chunk for another), while swap moves found it 10 out of 10 times for
30 candidates in ~6-20 ms.

Run 0 starts from the `initial` set (the top-K set), the other runs from random
sets, so the result is never worse than top-K by E.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from math import comb
from typing import Optional, Sequence

import numpy as np

from backend.retrieval import gpu
from backend.retrieval.scoring import energy

log = logging.getLogger("rag.annealer")

T_START = 1.0     # E differences are ~0.1-1 after rescaling, so early steps accept most moves
T_END = 0.001     # ... and the last steps accept almost no worse move
TIE = 1e-9        # energies closer than this are "the same"
BRUTE_FORCE_LIMIT = 3_000_000   # most sets brute_force() will check
DEVICES = ("auto", "cpu")


@dataclass(frozen=True)
class AnnealResult:
    chosen: list[int]   # indices into the candidates, most relevant first
    energy: float
    hits: int           # how many of the runs ended at this energy (a confidence hint)
    reads: int
    device: str = "cpu"           # where it ran: "gpu" or "cpu"
    note: Optional[str] = None    # why the GPU was not used (only when device="auto" fell back)


def swap_anneal(
    r: Sequence[float],
    s: np.ndarray,
    k: int,
    *,
    beta: float,
    reads: int,
    steps: int,
    seed: int = 0,
    initial: Optional[Sequence[int]] = None,
    t_start: float = T_START,
    t_end: float = T_END,
    device: str = "cpu",
) -> AnnealResult:
    """Best set of exactly min(k, len(r)) chunks for E = -sum r + beta * sum S (see scoring.py).
    device: "auto" = GPU if it works, else CPU | "cpu" = CPU only."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    s = _clean_pairs(s, n)
    if k < 1:
        raise ValueError("k must be at least 1")
    if reads < 1 or steps < 1:
        raise ValueError("reads and steps must be at least 1")
    if not 0 < t_end <= t_start:
        raise ValueError("need 0 < t_end <= t_start")
    if n == 0:
        raise ValueError("no candidates to choose from")
    if device not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}, got {device!r}")

    if k >= n:   # only one possible set: all of them
        everything = list(range(n))
        return AnnealResult(_by_relevance(everything, r), energy(everything, r, s, beta), reads, reads)

    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((reads, n)), axis=1)     # a random order of the candidates per run
    if initial is not None:
        order[0] = _start_order(initial, n, k)
    temps = _temperatures(steps, t_start, t_end)
    e0 = np.array([energy(c, r, s, beta) for c in order[:, :k]])

    def draw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One step's random numbers for every run. The GPU and the CPU both use this, in the same
        order, so they make the same moves and give the same result."""
        p = rng.integers(0, k, reads)          # position in `chosen` to swap out
        q = rng.integers(0, n - k, reads)      # position in `others` to swap in
        u = rng.random(reads)                  # decides whether a worse set is accepted
        return p, q, u

    note = None
    if device == "auto":
        saved = rng.bit_generator.state        # so a CPU redo starts from the same random numbers
        try:
            best = gpu.run(r, s, order, k, e0=e0, temps=temps, draw=draw, beta=beta, tie=TIE)
            return _finish(best, r, s, beta, reads, "gpu", None)
        except gpu.GpuUnavailable as exc:
            note = str(exc)
        except Exception as exc:   # e.g. GPU out of memory: redo this question on the CPU
            note = f"GPU run failed, used the CPU ({type(exc).__name__}: {exc})"
            log.warning("Annealing: %s", note)
        rng.bit_generator.state = saved

    best = _cpu_runs(r, s, k, order, e0, temps, draw, beta=beta)
    return _finish(best, r, s, beta, reads, "cpu", note)


def _temperatures(steps: int, t_start: float, t_end: float) -> list[float]:
    """From t_start down to t_end, falling by the same factor every step."""
    span = max(steps - 1, 1)
    return [t_start * (t_end / t_start) ** (step / span) for step in range(steps)]


def _cpu_runs(r: np.ndarray, s: np.ndarray, k: int, order: np.ndarray, e0: np.ndarray,
              temps: list[float], draw, *, beta: float) -> np.ndarray:
    """All runs side by side with numpy; returns the best set each run saw, shape (reads, k)."""
    reads, n = order.shape
    chosen, others = order[:, :k].copy(), order[:, k:].copy()
    rows = np.arange(reads)

    e = e0.copy()
    best_e, best_chosen = e.copy(), chosen.copy()
    for temperature in temps:
        p, q, u = draw()
        out, inn = chosen[rows, p], others[rows, q]
        # Redundancy of the incoming chunk with the set once `out` has left, minus that of `out`.
        red_in = s[inn[:, None], chosen].sum(axis=1) - s[inn, out]
        red_out = s[out[:, None], chosen].sum(axis=1)
        delta = -(r[inn] - r[out]) + beta * (red_in - red_out)
        accept = (delta <= 0) | (u < np.exp(-np.clip(delta, 0.0, None) / temperature))
        chosen[rows[accept], p[accept]] = inn[accept]
        others[rows[accept], q[accept]] = out[accept]
        e = e + np.where(accept, delta, 0.0)
        better = e < best_e - TIE      # an equally good set (float noise) does not replace the best
        best_e[better] = e[better]
        best_chosen[better] = chosen[better]
    return best_chosen


def _finish(best_chosen: np.ndarray, r: np.ndarray, s: np.ndarray, beta: float, reads: int,
            device: str, note: Optional[str]) -> AnnealResult:
    # Recompute exactly (the running total can drift by float rounding). Among equally good
    # sets, prefer the better-ranked candidates (lower index = more similar to the question).
    finals = np.array([energy(c, r, s, beta) for c in best_chosen])
    tied = np.flatnonzero(finals <= finals.min() + TIE)
    winner = min(tied, key=lambda run: sorted(best_chosen[run].tolist()))
    return AnnealResult(_by_relevance(best_chosen[winner].tolist(), r), float(finals[winner]), len(tied), reads,
                        device, note)


def brute_force(r: Sequence[float], s: np.ndarray, k: int, *, beta: float) -> tuple[list[int], float, int]:
    """The true best set by checking every possible one: (chosen, energy, number of sets checked).
    Only for small cases (tests, and `--exact` in backend.compare)."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    s = _clean_pairs(s, n)
    k = min(k, n)
    if k < 1:
        raise ValueError("need at least 1 candidate and k >= 1")
    total = comb(n, k)
    if total > BRUTE_FORCE_LIMIT:
        raise ValueError(f"{total:,} possible sets - too many to check one by one (limit {BRUTE_FORCE_LIMIT:,})")
    sets = np.array(list(itertools.combinations(range(n), k)), dtype=int)   # in lexicographic order
    e = -r[sets].sum(axis=1)
    for a, b in itertools.combinations(range(k), 2):
        e += beta * s[sets[:, a], sets[:, b]]
    best = int(np.flatnonzero(e <= e.min() + TIE)[0])   # ties: the better-ranked set, as in swap_anneal
    chosen = sets[best].tolist()
    return _by_relevance(chosen, r), energy(chosen, r, s, beta), total


def _clean_pairs(s: np.ndarray, n: int) -> np.ndarray:
    """Symmetric copy of the pair matrix with a zero diagonal (the swap maths relies on both)."""
    s = np.asarray(s, dtype=float)
    if s.shape != (n, n):
        raise ValueError(f"pair matrix must be {n}x{n}, got {s.shape}")
    s = (s + s.T) / 2.0
    np.fill_diagonal(s, 0.0)
    return s


def _start_order(initial: Sequence[int], n: int, k: int) -> np.ndarray:
    start = list(dict.fromkeys(int(i) for i in initial))
    if len(start) != k or not all(0 <= i < n for i in start):
        raise ValueError(f"initial must be {k} different candidate indices")
    taken = set(start)
    return np.array(start + [i for i in range(n) if i not in taken])


def _by_relevance(chosen: Sequence[int], r: np.ndarray) -> list[int]:
    return sorted((int(i) for i in chosen), key=lambda i: (-r[i], i))
