"""Sampler drivers. emcee is the production sampler; the registry/interface is
kept minimal so zeus / nested / gradient samplers can be added later."""

from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["SamplerOutput", "EmceeSampler", "SAMPLER_REGISTRY", "default_n_walkers"]


def default_n_walkers(n_params: int) -> int:
    return max(32, 2 * n_params + 2)


def _make_batched_log_prob(logpost, n, *, n_processes=None, pool_inputs=None):
    """Build the vectorized ``(B, n) -> (B,)`` log-posterior emcee calls each step.

    With a single JAX device this is ``jax.jit(jax.vmap(logpost))``. With multiple
    devices — e.g. ``TAHR_CPU_DEVICES=N`` exposes N host CPU devices — the walker batch
    is sharded across devices with ``jax.pmap`` (``vmap`` within each shard) for
    data-parallel evaluation, which scales across cores better than XLA's single-device
    intra-op threadpool. The batch is padded to a multiple of the device count and
    unpadded on return, so any batch size works (emcee passes the full ensemble once,
    then half-ensembles each step).

    If ``n_processes`` (>1) is given together with ``pool_inputs`` (the picklable
    ``build_problem`` arguments), the batch is instead fanned out to a ``spawn``
    process pool of single-threaded JAX workers (see ``tahr.mcmc._pool``). This is
    the experimental per-core data-parallel backend; it is default-off. The caller
    owns the returned object's lifetime — if it has a ``.close()`` it must be
    closed when sampling finishes.
    """
    if n_processes and int(n_processes) > 1:
        if pool_inputs is None:
            raise ValueError("n_processes>1 requires pool_inputs (build_problem args)")
        from ._pool import PoolBatchedLogProb
        return PoolBatchedLogProb(pool_inputs, int(n_processes), n)

    n_dev = jax.local_device_count()
    if n_dev <= 1:
        vmapped = jax.jit(jax.vmap(logpost))
        return lambda y_batch: np.asarray(vmapped(jnp.asarray(y_batch)))

    pmapped = jax.pmap(lambda yb: jax.vmap(logpost)(yb))

    def log_prob(y_batch):
        y_batch = np.asarray(y_batch)
        B = y_batch.shape[0]
        per = -(-B // n_dev)  # ceil
        pad = n_dev * per - B
        if pad:
            y_batch = np.concatenate([y_batch, np.repeat(y_batch[-1:], pad, axis=0)], axis=0)
        out = np.asarray(pmapped(jnp.asarray(y_batch.reshape(n_dev, per, n))))
        return out.reshape(-1)[:B]

    return log_prob


def _resolve_moves(moves):
    """Map the ``moves`` argument to an emcee moves spec.

    The package samples on the *smooth, unconstrained* y-space (sigmoid box +
    ordered transforms, no hard boundaries), so differential-evolution moves mix
    these curved/correlated Voigt posteriors far better than the default stretch
    move — without the boundary-pinning that would otherwise trouble DE. The
    blend below benchmarked at ~1.5x min-ESS/sec (and markedly better R-hat) on a
    24-param multi-component fit vs. pure stretch; see ``[private benchmarks]``.

    Accepts ``"de"`` (the blend, default), ``"stretch"`` / ``None`` (emcee's
    default StretchMove, for reproducing older runs), or a raw emcee moves
    object/list which is passed through unchanged.
    """
    import emcee

    if moves == "de":
        return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    if moves in (None, "stretch"):
        return None
    return moves


@dataclass(frozen=True)
class SamplerOutput:
    chain_y: np.ndarray          # (n_walkers, n_post, n_params) post-burn, y-space
    accept_fraction: float
    n_eval: int
    log_prob: np.ndarray | None  # (n_walkers, n_post) if stored
    wall_s: float
    name: str
    # n_steps="auto" (windowed controller) extras — None on the fixed-steps path
    n_steps_run: int | None = None    # true sampler steps actually taken
    burn_used: int | None = None      # true-step burn actually discarded
    controller: dict | None = None    # per-window history + convergence verdict


class EmceeSampler:
    name = "emcee"

    def run(self, problem, *, n_walkers, n_steps, burn, seed, init_jitter=0.3,
            init_from_pipeline=True, moves="de", progress=False,
            store_log_prob=False, n_processes=None, pool_inputs=None,
            convergence=None, log_prob_backend=None) -> SamplerOutput:
        import emcee

        n = problem.n_params
        if log_prob_backend is not None:
            # pre-built backend (e.g. the fastlike fork pool); run() owns its
            # lifetime and closes it in the finally below
            log_prob = log_prob_backend
        else:
            log_prob = _make_batched_log_prob(
                problem.log_posterior_from_y, n,
                n_processes=n_processes, pool_inputs=pool_inputs)

        try:
            rng = np.random.default_rng(seed)
            if init_from_pipeline:
                p0 = problem.y_init[None, :] + init_jitter * rng.standard_normal((n_walkers, n))
            else:
                # draw uniformly across the axis box, mapped to y
                p0 = init_jitter * rng.standard_normal((n_walkers, n))
            # fully-smooth target => every y is finite; assert as a guard
            lp0 = log_prob(p0)
            if not np.all(np.isfinite(lp0)):
                bad = int(np.sum(~np.isfinite(lp0)))
                raise RuntimeError(f"{bad}/{n_walkers} initial walkers have non-finite log-prob "
                                   "(unexpected for the smooth box/ordering scheme)")

            sampler = emcee.EnsembleSampler(n_walkers, n, log_prob, vectorize=True,
                                            moves=_resolve_moves(moves))
            t0 = time.perf_counter()
            if n_steps == "auto":
                from .controller import ConvergenceConfig, run_windowed
                from .diagnostics import compute_diagnostics
                cfg = convergence or ConvergenceConfig()

                def _diag(samples_named):
                    return compute_diagnostics(
                        samples_named,
                        accept_prob=float(np.mean(sampler.acceptance_fraction)),
                        num_warmup=0, prior_spec=problem.prior_spec,
                        ordering_notes=problem.ordering_notes)

                chain_post, burn_stored, report = run_windowed(
                    sampler, p0, cfg, param_names=problem.param_names,
                    compute_diagnostics_fn=_diag, progress=progress)
                wall = time.perf_counter() - t0
                thin = report["thin"]
                chain_y = np.transpose(chain_post, (1, 0, 2))       # (nw, n_post, n)
                lp = None
                if store_log_prob:
                    lp = np.transpose(sampler.get_log_prob(discard=burn_stored), (1, 0))
                return SamplerOutput(
                    chain_y=chain_y,
                    accept_fraction=float(np.mean(sampler.acceptance_fraction)),
                    n_eval=int(n_walkers * report["true_steps"]), log_prob=lp,
                    wall_s=wall, name=self.name,
                    n_steps_run=int(report["true_steps"]),
                    burn_used=int(burn_stored * thin), controller=report)

            sampler.run_mcmc(p0, n_steps, progress=progress)
            wall = time.perf_counter() - t0
        finally:
            # the process pool (if any) owns OS resources; always tear it down
            if hasattr(log_prob, "close"):
                log_prob.close()

        chain_y = np.transpose(sampler.get_chain(), (1, 0, 2))[:, burn:, :]  # (nw, n_post, n)
        lp = None
        if store_log_prob:
            lp = np.transpose(sampler.get_log_prob(), (1, 0))[:, burn:]
        return SamplerOutput(
            chain_y=chain_y, accept_fraction=float(np.mean(sampler.acceptance_fraction)),
            n_eval=int(n_walkers * n_steps), log_prob=lp, wall_s=wall, name=self.name,
            n_steps_run=int(n_steps), burn_used=int(burn))


SAMPLER_REGISTRY = {"emcee": EmceeSampler}
