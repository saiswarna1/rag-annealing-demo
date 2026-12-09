"""
Swap annealing on an NVIDIA GPU (CuPy). Used by annealer.swap_anneal when
ANNEAL_DEVICE=auto and a GPU works; otherwise the CPU version runs instead.

SAME RESULT AS THE CPU: the GPU gets the very same random numbers the CPU version
would draw (made on the CPU, in the same order), the same starting sets and the same
temperatures, so every run makes the same moves and ends with the same set. Only
the maths of the moves runs on the GPU - one GPU thread per run, all its steps in
one go. (Calling the GPU once per step from Python, as the numpy version works,
would be slower than the CPU.)

The steps are sent in chunks of CHUNK_STEPS: while the GPU works on one chunk, the
CPU makes the random numbers for the next one, and memory stays small even for
very many runs and steps.

status() checks once per process (CuPy installed? GPU visible? kernel compiles and
runs?) and remembers the answer; run() raises GpuUnavailable when it is not usable.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("rag.gpu")

THREADS_PER_BLOCK = 64
CHUNK_STEPS = 250

# --fmad=false: no fused multiply-add, so the sums round like numpy's.
_COMPILE_OPTIONS = ("--fmad=false",)

_KERNEL_SOURCE = r"""
// One thread = one run, for steps first .. first+count-1. Same moves and the same
// acceptance rule as annealer._cpu_runs; ps/qs/us = that chunk's random numbers [step][run].
extern "C" __global__ void swap_anneal(
    const double* __restrict__ r, const double* __restrict__ s, const double* __restrict__ temps,
    const int* __restrict__ ps, const int* __restrict__ qs, const double* __restrict__ us,
    int* order, int* best, double* e_now, double* e_best,
    const int n, const int k, const int reads, const int first, const int count,
    const double beta, const double tie)
{
    const int run = blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= reads) return;
    int* chosen = order + (long long)run * n;     // the first k of this run's order are chosen
    int* others = chosen + k;
    int* mine = best + (long long)run * k;
    double e = e_now[run], be = e_best[run];

    for (int t = 0; t < count; ++t) {
        const long long at = (long long)t * reads + run;
        const int p = ps[at], q = qs[at];         // position in chosen to swap out / in others to swap in
        const int out = chosen[p], inn = others[q];
        const double* s_in = s + (long long)inn * n;
        const double* s_out = s + (long long)out * n;
        // Redundancy of the incoming chunk with the set once `out` has left, minus that of `out`.
        double sum_in = 0.0, red_out = 0.0;
        for (int a = 0; a < k; ++a) {
            const int c = chosen[a];
            sum_in += s_in[c];
            red_out += s_out[c];
        }
        const double red_in = sum_in - s_in[out];
        const double delta = -(r[inn] - r[out]) + beta * (red_in - red_out);
        const double uphill = delta > 0.0 ? delta : 0.0;
        if (delta <= 0.0 || us[at] < exp(-uphill / temps[first + t])) {
            chosen[p] = inn;
            others[q] = out;
            e += delta;
        }
        if (e < be - tie) {                       // an equally good set (float noise) does not replace the best
            be = e;
            for (int a = 0; a < k; ++a) mine[a] = chosen[a];
        }
    }
    e_now[run] = e;
    e_best[run] = be;
}
"""

Draw = Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]]


class GpuUnavailable(RuntimeError):
    """No usable GPU (the message says why, e.g. CuPy not installed or no NVIDIA GPU)."""


_lock = threading.Lock()
_checked = False
_kernel = None            # the compiled kernel, once status() has found a working GPU
_reason = "not checked yet"


def status() -> tuple[bool, str]:
    """(usable, detail). detail = the GPU's name, or why it cannot be used. Checked once per process."""
    global _checked, _kernel, _reason
    with _lock:
        if not _checked:
            _kernel, _reason = _probe()
            _checked = True
            (log.info if _kernel is not None else log.warning)(
                "Annealing GPU: %s", _reason if _kernel is not None else f"not used - {_reason}")
        return _kernel is not None, _reason


def reset() -> None:
    """Forget the status() result (for tests)."""
    global _checked, _kernel, _reason
    with _lock:
        _checked, _kernel, _reason = False, None, "not checked yet"


def run(r: np.ndarray, s: np.ndarray, order: np.ndarray, k: int, *, e0: np.ndarray,
        temps: list[float], draw: Draw, beta: float, tie: float) -> np.ndarray:
    """Best set each run saw, shape (reads, k).

    order  each run's start (reads x n, the first k are chosen)
    e0     each run's starting energy
    temps  temperature per step
    draw   the next step's random numbers (p, q, u), one of each per run
    s must be symmetric with a zero diagonal.
    """
    usable, reason = status()
    if not usable:
        raise GpuUnavailable(reason)
    import cupy as cp

    reads, n = order.shape
    steps = len(temps)
    d_r = cp.asarray(np.ascontiguousarray(r, dtype=np.float64))
    d_s = cp.asarray(np.ascontiguousarray(s, dtype=np.float64))
    d_temps = cp.asarray(np.asarray(temps, dtype=np.float64))
    d_order = cp.asarray(np.ascontiguousarray(order, dtype=np.int32))
    d_best = cp.asarray(np.ascontiguousarray(order[:, :k], dtype=np.int32))
    d_e = cp.asarray(np.asarray(e0, dtype=np.float64))
    d_best_e = d_e.copy()
    blocks = (reads + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

    for first in range(0, steps, CHUNK_STEPS):
        count = min(CHUNK_STEPS, steps - first)
        p = np.empty((count, reads), dtype=np.int32)
        q = np.empty((count, reads), dtype=np.int32)
        u = np.empty((count, reads), dtype=np.float64)
        for t in range(count):
            p[t], q[t], u[t] = draw()
        _kernel((blocks,), (THREADS_PER_BLOCK,),
                (d_r, d_s, d_temps, cp.asarray(p), cp.asarray(q), cp.asarray(u),
                 d_order, d_best, d_e, d_best_e,
                 np.int32(n), np.int32(k), np.int32(reads), np.int32(first), np.int32(count),
                 np.float64(beta), np.float64(tie)))
    return cp.asnumpy(d_best).astype(np.int64)   # waits for the GPU to finish


def _probe() -> tuple[Optional[object], str]:
    try:
        import cupy as cp
    except Exception as exc:   # not installed, or a broken install
        return None, f"CuPy is not installed ({type(exc).__name__}: {exc})"
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        return None, f"no NVIDIA GPU found ({_short(exc)})"
    if count < 1:
        return None, "no NVIDIA GPU found"
    try:
        kernel = cp.RawKernel(_KERNEL_SOURCE, "swap_anneal", options=_COMPILE_OPTIONS)
        kernel.compile()
        _smoke_test(cp, kernel)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    except Exception as exc:
        return None, f"the GPU could not run the annealing ({_short(exc)})"
    return kernel, name


def _smoke_test(cp, kernel) -> None:
    """A tiny run (3 candidates, pick 1) whose answer is obvious: candidate 2 is the most relevant."""
    steps, reads = 50, 2
    rng = np.random.default_rng(0)
    p = np.zeros((steps, reads), dtype=np.int32)
    q = rng.integers(0, 2, (steps, reads)).astype(np.int32)
    u = rng.random((steps, reads))
    best = cp.asarray(np.array([[0], [1]], dtype=np.int32))
    e = cp.asarray(np.array([-0.1, -0.2]))
    kernel((1,), (THREADS_PER_BLOCK,),
           (cp.asarray(np.array([0.1, 0.2, 0.9])), cp.zeros((3, 3), dtype=cp.float64),
            cp.asarray(np.full(steps, 0.01)), cp.asarray(p), cp.asarray(q), cp.asarray(u),
            cp.asarray(np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int32)), best, e, e.copy(),
            np.int32(3), np.int32(1), np.int32(reads), np.int32(0), np.int32(steps),
            np.float64(1.0), np.float64(1e-9)))
    got = cp.asnumpy(best).ravel().tolist()
    if got != [2, 2]:
        raise RuntimeError(f"test run gave {got}, expected [2, 2]")


def _short(exc: Exception) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}"[:200]
