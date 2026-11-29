"""Fork process pool over the NumPy log-posterior — the many-core walker engine.

Workers are plain Python processes running :class:`NumpyLogPosterior` — one
compute thread each, no XLA, no thread pools — so N processes genuinely use N
cores. A pool of JAX workers does not: each worker's XLA runtime keeps its own
thread pools, and in benchmarks it scaled worse than a single JAX process.

Start method: ``fork`` by default (the spec transfers by copy-on-write; workers
never touch JAX state, so the only fork exposure is the fork moment itself) with
a smoke-eval timeout that rebuilds the pool with ``spawn`` if fork misbehaves
(spawn pickles the spec — a few MB — and re-imports numpy/scipy only, ~0.3 s;
user scripts then need the standard ``if __name__ == "__main__"`` guard).
"""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from .model import make_log_posterior
from .spec import FrozenModelSpec

__all__ = ["NumpyPoolBackend"]

_G: dict = {}


def _limit_worker_threads():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:  # binds already-loaded BLAS pools too (env alone can't, post-import)
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _init_worker(spec_or_none):
    _limit_worker_threads()
    if spec_or_none is not None:                      # spawn path
        _G["f"] = make_log_posterior(spec_or_none)
    # fork path: _G["f"] arrived by copy-on-write from the parent
    # warm the (possibly numba-jitted) Voigt kernel; cache=True makes this a
    # disk-cache load after the first process ever compiled it
    from .voigt import fused_tau_available, voigt_H
    voigt_H(np.array([1e-3]), np.zeros((2, 1)))
    fused_tau_available()       # fused-kernel self-check (cached; a no-op after fork)


def _eval_shard(y_shard):
    return _G["f"](y_shard)


class NumpyPoolBackend:
    """Batched log-posterior ``(B, n) -> (B,)`` over a process pool.

    emcee (``vectorize=True``) calls this once per half-ensemble; the batch is
    split into ``min(n_processes, B)`` contiguous shards. Efficiency is highest
    when ``B >= 2 * n_processes``; below ~1.5 evals/worker/call the IPC overhead
    dominates (which is why ``backend="auto"`` requires a decent walker count).
    """

    def __init__(self, spec: FrozenModelSpec, n_processes: int | None = None,
                 start_method: str | None = None, smoke_timeout_s: float = 30.0):
        self.spec = spec
        self.n_processes = int(n_processes or (os.cpu_count() or 1))
        self.n_params = spec.n_params
        self._serial = make_log_posterior(spec)       # fallback + tiny batches
        self._pool = None
        self.start_method = None

        methods = mp.get_all_start_methods()
        order = ([start_method] if start_method
                 else (["fork", "spawn"] if "fork" in methods else ["spawn"]))
        y0 = np.zeros((2, spec.n_params))
        last_exc: Exception | None = None
        for method in order:
            try:
                pool = self._build(method)
                res = pool.map_async(_eval_shard, [y0])
                out = res.get(timeout=smoke_timeout_s)     # fork-deadlock guard
                ref = self._serial(y0)
                got = np.asarray(out[0])
                # RELATIVE agreement: workers are pinned to one BLAS thread while
                # the parent is not, so the marginal-continuum matmul reduces in a
                # different order and the last ~3 ulp differ. That is float
                # non-determinism, not a wrong likelihood — an absolute-only
                # tolerance rejects it as soon as |log-posterior| exceeds ~1e4
                # (measured: rel 4.4e-13 = abs 1.3e-8 on a 22-parameter fit). A real
                # mismatch is orders of magnitude larger (rel ~1e-5).
                if not np.allclose(got, ref, rtol=1e-9, atol=1e-6):
                    raise RuntimeError(
                        "pool smoke eval mismatch vs serial: "
                        f"worker={got!r} serial={ref!r} "
                        f"max|rel|={np.max(np.abs((got - ref) / np.where(ref, ref, 1))):.3e}")
                self._pool = pool
                self.start_method = method
                return
            except Exception as exc:                      # noqa: BLE001
                last_exc = exc
                try:
                    pool.terminate()
                    pool.join()
                except Exception:
                    pass
        raise RuntimeError(
            f"NumpyPoolBackend: no start method worked ({order}); last: {last_exc!r}")

    def _build(self, method: str):
        ctx = mp.get_context(method)
        if method == "fork":
            _G["f"] = self._serial                        # COW into children
            return ctx.Pool(self.n_processes, initializer=_init_worker,
                            initargs=(None,))
        return ctx.Pool(self.n_processes, initializer=_init_worker,
                        initargs=(self.spec,))

    def __call__(self, y_batch):
        y = np.asarray(y_batch, np.float64)
        if y.ndim == 1:
            y = y[None, :]
        B = y.shape[0]
        k = min(self.n_processes, B)
        if self._pool is None or k <= 1:
            return self._serial(y)
        shards = np.array_split(y, k, axis=0)
        out = self._pool.map(_eval_shard, shards)
        return np.concatenate([np.asarray(o) for o in out], axis=0)

    def close(self):
        """Shut the worker pool down (idempotent); later calls evaluate serially."""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
