"""Process-pool backend for the emcee batched log-posterior (experimental).

Why this exists
---------------
``tahr``'s default batched log-prob is ``jax.jit(jax.vmap(log_posterior))`` on a
single host CPU device. XLA evaluates that batch with its own intra-op thread
pool, which (for this Voigt workload) does **not** spread one ensemble step
across many cores well — a many-core machine mostly sits idle while one emcee
step runs, and stacking ``TAHR_CPU_DEVICES`` + ``pmap`` only buys a modest factor.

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
* **CPU affinity pinning.** XLA 0.10's CPU backend spawns one Eigen/TFRT thread
  per logical CPU regardless of ``OMP_NUM_THREADS`` or
  ``--xla_cpu_multi_thread_eigen=false``. Env-var pinning is therefore
  insufficient. Instead we use ``psutil`` (or the ``sched_setaffinity`` syscall)
  in the worker initializer to restrict each worker process to exactly one core
  *before* JAX is imported; threads inherit their creator's affinity, so all of
  XLA's threads end up on that one core and N workers drive N cores. A
  ``multiprocessing.Queue`` pre-filled with CPU indices lets each worker pop a
  unique index without a shared counter.
* **Picklable payload only.** Jitted closures and ``SamplingProblem`` are not
  picklable across spawn, so we ship the *inputs* to ``build_problem``
  (pipeline, spectrum, windows, priors, ordering, flags) — all equinox/dataclass
  /ndarray objects — and each worker calls ``build_problem`` once itself.
* **No persistent compilation cache.** Each worker compiles ``log_posterior``
  itself. A shared on-disk cache can hold executables built for different CPU
  features than a worker sees, which triggers XLA "machine type doesn't match"
  (possible SIGILL) warnings and recompile churn.

The backend is **default-off** and only used on the JAX backend (``backend="jax"``,
or ``"auto"`` when it falls back to JAX):
``mcmc_fit(..., n_processes=None)`` keeps the single-process path byte-for-byte;
``n_processes=k`` (k>1) routes the batch through a pool of ``k`` workers. The
NumPy fork pool (``backend="pool"``) scales better and is preferred.
"""

from __future__ import annotations

import multiprocessing as _mp
import os

import numpy as np

__all__ = ["PoolBatchedLogProb", "JAX_CACHE_DIR"]

JAX_CACHE_DIR = "/tmp/tahr_jax_cache"

# --- module-level worker state (one per process) -------------------------------
_WORKER = {}


def _set_cpu_affinity(cpu_id: int | None) -> None:
    """Restrict this process to a single CPU core.

    XLA 0.10 ignores ``OMP_NUM_THREADS`` / ``--xla_cpu_multi_thread_eigen=false``
    at the thread-count level — it still launches its own TFRT/Eigen pool sized to
    the host's logical CPU count. Setting process-level CPU affinity is the only
    reliable way to prevent N workers from each grabbing every core. All of the
    worker's threads land on that one core; the OS schedules them there, giving the
    worker exactly one core's worth of CPU.
    """
    if cpu_id is None:
        return
    try:
        import psutil
        psutil.Process(os.getpid()).cpu_affinity([int(cpu_id)])
    except Exception:
        # Fall back to os.sched_setaffinity if available (Linux)
        try:
            os.sched_setaffinity(0, {int(cpu_id)})
        except Exception:
            pass  # best-effort; not fatal


def _setup_env_hints() -> None:
    """Set thread-count env vars and XLA flags before JAX is imported.

    These don't fully prevent XLA from spawning threads (see note above), but
    they help with OpenBLAS/MKL/Eigen and reduce memory overhead slightly.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    prev = os.environ.get("XLA_FLAGS", "")
    flags = "--xla_cpu_multi_thread_eigen=false"
    os.environ["XLA_FLAGS"] = (prev + " " + flags).strip() if prev else flags
    # persistent compile cache DISABLED: the on-disk cache was written by a process
    # with different CPU features than the spawn workers see (avx512 mismatch), which
    # triggered XLA AOT "machine type doesn't match ... could lead to SIGILL" warnings
    # and recompile churn that inflated system load. Each worker compiling once itself
    # is correct and inexpensive here.
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)


def _worker_init(build_inputs, cpu_queue) -> None:
    """Pool initializer: set env hints, import JAX, pin CPU affinity, build problem.

    ``cpu_queue`` is a ``multiprocessing.Queue`` pre-filled with unique CPU indices
    (0, 1, 2, …). Each worker pops one index. Affinity is set *before* JAX is
    imported, so every thread XLA creates inherits it and stays on that one core.
    """
    _setup_env_hints()

    # --- pin to a single CPU core BEFORE importing jax --------------------------
    # XLA's CPU backend creates its Eigen/TFRT threadpool at import / first compile,
    # sized to the host CPU count. New threads inherit the *creating* thread's CPU
    # affinity, so we must restrict this process to one core BEFORE jax is imported;
    # then every XLA thread lands on that single core. (Pinning *after* import — the
    # mistake to avoid — leaves the already-spawned pool unpinned → N workers each
    # grab every core → catastrophic oversubscription, a load of ~10x the core count.)
    cpu_id = None
    try:
        cpu_id = cpu_queue.get_nowait()
    except Exception:
        pass
    _set_cpu_affinity(cpu_id)

    import jax
    import jax.numpy as jnp

    # persistent compile cache intentionally NOT enabled here (cross-machine
    # CPU-feature mismatch caused AOT reload/SIGILL warnings + recompile churn).

    # Re-assert affinity after import (belt-and-suspenders: any threads jax spawned
    # inherited the pin above; this catches the calling thread if import reset it).
    _set_cpu_affinity(cpu_id)
    _WORKER["cpu_id"] = cpu_id

    # --- build sampling problem + jit(vmap) ------------------------------------
    from .problem import build_problem

    (pipeline, spectrum, windows, priors, ordering,
     sample_continuum_loc, filter_fn, marginalize_continuum, continuum_prior) = build_inputs
    problem = build_problem(
        pipeline, spectrum, windows, priors=priors, ordering=ordering,
        sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn,
        marginalize_continuum=marginalize_continuum, continuum_prior=continuum_prior)

    batched = jax.jit(jax.vmap(problem.log_posterior_from_y))

    def _eval(y_shard: np.ndarray) -> np.ndarray:
        return np.asarray(batched(jnp.asarray(y_shard)))

    _WORKER["eval"] = _eval
    _WORKER["n"] = int(problem.n_params)
    # Warm-up compile in the initializer so it's amortized / shared via disk cache.
    _eval(np.asarray(problem.y_init, np.float64)[None, :])


def _worker_eval(y_shard: np.ndarray) -> np.ndarray:
    return _WORKER["eval"](y_shard)


class PoolBatchedLogProb:
    """Callable ``(B, n) -> (B,)`` log-posterior backed by a spawn process pool.

    Each ``__call__`` splits the walker batch into ``n_processes`` contiguous
    shards, evaluates them in parallel (each worker runs JAX pinned to one core),
    and concatenates. emcee calls this once per ensemble (full batch) and then
    twice per step (half-ensembles), so shards re-balance automatically with B.
    """

    def __init__(self, build_inputs, n_processes: int, n_params: int):
        self.n_processes = int(n_processes)
        self.n = int(n_params)

        ctx = _mp.get_context("spawn")

        # Pre-fill a queue with unique CPU indices so each worker pins to one core.
        # We pick from the available logical CPUs in the parent's affinity set.
        try:
            available = sorted(os.sched_getaffinity(0))
        except Exception:
            available = list(range(os.cpu_count() or 64))
        # Stride through available CPUs so workers spread evenly even if n_processes
        # < len(available). If n_processes > len(available), some cores are reused.
        cpu_ids = [available[i % len(available)] for i in range(self.n_processes)]
        cpu_queue = ctx.Queue()
        for cid in cpu_ids:
            cpu_queue.put(cid)
        self._cpu_queue = cpu_queue

        self._pool = ctx.Pool(
            processes=self.n_processes,
            initializer=_worker_init,
            initargs=(build_inputs, cpu_queue),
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
        """Shut the worker pool down (idempotent)."""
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
                      sample_continuum_loc=True, filter_fn=None,
                      marginalize_continuum=False, continuum_prior=None):
    """Bundle the (picklable) ``build_problem`` arguments for the worker init."""
    return (pipeline, spectrum, windows, priors, ordering,
            sample_continuum_loc, filter_fn, marginalize_continuum, continuum_prior)
