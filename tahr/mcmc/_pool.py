"""Process-pool backend for the emcee batched log-posterior (experimental).

Why this exists
---------------
``tahr``'s default batched log-prob is ``jax.jit(jax.vmap(log_posterior))`` on a
single host CPU device. XLA evaluates that batch with its own intra-op thread
pool, which (for this Voigt workload) does **not** spread one ensemble step
across many cores well — a 64-core box mostly sits idle while one emcee step
runs, and stacking ``TAHR_CPU_DEVICES`` + ``pmap`` only buys a modest factor.

This module is an *alternative* data-parallel backend: a ``multiprocessing``
process pool where each worker owns its own single-threaded JAX, rebuilds the
``SamplingProblem`` once in an initializer, and evaluates a shard of the walker
batch with its own ``jit(vmap(log_posterior))``. emcee still drives the chain in
the parent; only the per-step batch evaluation is fanned out.

Design constraints (deliberate)
-------------------------------
* **spawn**, not fork. Forking a process that has already imported JAX/XLA copies
  a live runtime with its threadpools/file descriptors into the child and
  deadlocks or silently misbehaves. We use a ``spawn`` context and import JAX
  *inside* the worker, after pinning threads.
* **One thread per worker.** ``XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
  intra_op_parallelism_threads=1`` plus ``OMP/OPENBLAS/MKL_NUM_THREADS=1`` are
  set in the initializer *before* JAX is imported, so N workers ≈ N cores
  instead of N×(cores) oversubscription on this box.
* **Picklable payload only.** Jitted closures and ``SamplingProblem`` are not
  picklable across spawn, so we ship the *inputs* to ``build_problem``
  (pipeline, spectrum, windows, priors, ordering, flags) — all equinox/dataclass
  /ndarray objects — and each worker calls ``build_problem`` once itself.
* **Shared compilation cache.** ``jax_compilation_cache_dir`` points every worker
  at one on-disk cache so the (identical) ``log_posterior`` is compiled once and
  reused by the other workers, instead of each paying full XLA compile time.

The backend is **default-off**: ``mcmc_fit(..., n_processes=None)`` keeps the
original single-device path byte-for-byte. ``n_processes=k`` (k>1) routes the
batch through a pool of ``k`` workers.
"""

from __future__ import annotations

import multiprocessing as _mp
import os

import numpy as np

__all__ = ["PoolBatchedLogProb", "JAX_CACHE_DIR"]

JAX_CACHE_DIR = "/tmp/tahr_jax_cache"

# --- module-level worker state (one per process) -------------------------------
_WORKER = {}


def _pin_threads_and_cache() -> None:
    """Pin the worker to a single math thread and enable the on-disk JIT cache.

    Must run *before* JAX is imported in the worker process.
    """
    os.makedirs(JAX_CACHE_DIR, exist_ok=True)
    # One thread for every CPU math backend the worker might touch.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    # Single-threaded XLA CPU backend (don't let each worker grab all cores).
    # NB: ``--xla_cpu_multi_thread_eigen=false`` is the flag that collapses XLA's
    # CPU intra-op Eigen threadpool to the calling thread; combined with the
    # OMP/MKL/OpenBLAS=1 env above this keeps each worker ~1 core, so N workers
    # ≈ N cores instead of N×(cores) oversubscription. (An earlier version also
    # appended ``intra_op_parallelism_threads=1`` here, but that is not a valid
    # XLA_FLAGS token — it lacks the ``--`` prefix and is silently dropped — so
    # it was misleading dead text and has been removed.)
    prev = os.environ.get("XLA_FLAGS", "")
    flags = "--xla_cpu_multi_thread_eigen=false"
    os.environ["XLA_FLAGS"] = (prev + " " + flags).strip() if prev else flags
    # Persistent compilation cache shared by all workers (compile once, reuse).
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", JAX_CACHE_DIR)


def _worker_init(build_inputs) -> None:
    """Pool initializer: pin threads, import JAX, build the problem + jit(vmap)."""
    _pin_threads_and_cache()

    import jax
    import jax.numpy as jnp

    # Belt-and-suspenders: also set via the config API (covers cache + 1 device).
    try:
        jax.config.update("jax_compilation_cache_dir", JAX_CACHE_DIR)
        # Cache even "fast" compiles so workers actually share artifacts.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    except Exception:
        pass

    from .problem import build_problem

    (pipeline, spectrum, windows, priors, ordering,
     sample_continuum_loc, filter_fn) = build_inputs
    problem = build_problem(
        pipeline, spectrum, windows, priors=priors, ordering=ordering,
        sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn)

    batched = jax.jit(jax.vmap(problem.log_posterior_from_y))

    def _eval(y_shard: np.ndarray) -> np.ndarray:
        return np.asarray(batched(jnp.asarray(y_shard)))

    _WORKER["eval"] = _eval
    _WORKER["n"] = int(problem.n_params)
    # Trigger compilation now (in the initializer) so it's amortized / cached and
    # not counted against the first real step.
    _eval(np.asarray(problem.y_init, np.float64)[None, :])


def _worker_eval(y_shard: np.ndarray) -> np.ndarray:
    return _WORKER["eval"](y_shard)


class PoolBatchedLogProb:
    """Callable ``(B, n) -> (B,)`` log-posterior backed by a spawn process pool.

    Each ``__call__`` splits the walker batch into ``n_processes`` contiguous
    shards, evaluates them in parallel (each worker runs single-threaded JAX),
    and concatenates. emcee calls this once per ensemble (full batch) and then
    twice per step (half-ensembles), so shards re-balance automatically with B.
    """

    def __init__(self, build_inputs, n_processes: int, n_params: int):
        self.n_processes = int(n_processes)
        self.n = int(n_params)
        ctx = _mp.get_context("spawn")
        self._pool = ctx.Pool(
            processes=self.n_processes,
            initializer=_worker_init,
            initargs=(build_inputs,),
        )

    def __call__(self, y_batch) -> np.ndarray:
        y_batch = np.asarray(y_batch, np.float64)
        B = y_batch.shape[0]
        if B == 0:
            return np.empty((0,), np.float64)
        k = min(self.n_processes, B)
        # contiguous shards (np.array_split handles non-divisible B)
        shards = np.array_split(y_batch, k, axis=0)
        results = self._pool.map(_worker_eval, shards)
        return np.concatenate([np.asarray(r) for r in results], axis=0)

    def close(self) -> None:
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


def make_build_inputs(pipeline, spectrum, windows, *, priors=None, ordering=None,
                      sample_continuum_loc=False, filter_fn=None):
    """Bundle the (picklable) ``build_problem`` arguments for the worker init."""
    return (pipeline, spectrum, windows, priors, ordering,
            sample_continuum_loc, filter_fn)
