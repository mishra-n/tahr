"""`mcmc_fit` — the public MCMC entry point (emcee, gradient-free)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .axis import axis_to_raw
from .diagnostics import compute_diagnostics
from .problem import build_problem
from .result import MCMCResult
from .sampler import SAMPLER_REGISTRY, default_n_walkers

__all__ = ["mcmc_fit"]


def mcmc_fit(pipeline, spectrum, windows, *,
             priors=None, ordering=None,
             sampler="emcee",
             n_walkers=None, n_steps=2000, burn=500, seed=0,
             init_from_pipeline=True, init_jitter=0.3, moves="de",
             sample_continuum_loc=False,
             main_absorber_indices=(0,),
             filter_fn=None, progress=True, store_log_prob=False,
             n_processes=None) -> MCMCResult:
    """Sample the posterior of a tahr pipeline with emcee.

    Bounds default to the model's hard bounds (inherited from the fitted pipeline);
    override per-parameter via ``priors`` (PriorSpec). Impose ordering with
    ``ordering=[VelocityOrder([...]), ColumnOrder("HI", [...])]``. Constraints are
    fully smooth (sigmoid box + ordered transform; no -inf), so acceptance stays
    high and the scheme is gradient-ready for future samplers.

    ``moves`` selects the emcee proposal: ``"de"`` (default) is a
    differential-evolution blend that mixes these curved, correlated posteriors
    ~1.5x faster (min-ESS/sec) than the affine-invariant stretch move on the
    smooth y-space; pass ``"stretch"`` (or ``None``) to recover emcee's default
    StretchMove for reproducing older runs, or a raw emcee moves object/list.

    ``n_processes`` (experimental, default ``None`` = single-device path) routes
    the per-step batched log-posterior through a ``spawn`` process pool of
    single-threaded JAX workers (``tahr.mcmc._pool``) for per-core
    data-parallelism. ``None`` or ``1`` keeps the original
    ``jit(vmap(log_posterior))`` single-device backend unchanged.
    """
    problem = build_problem(pipeline, spectrum, windows, priors=priors, ordering=ordering,
                            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn)
    pool_inputs = None
    if n_processes and int(n_processes) > 1:
        from ._pool import make_build_inputs
        pool_inputs = make_build_inputs(
            pipeline, spectrum, windows, priors=priors, ordering=ordering,
            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn)
    n = problem.n_params
    names = problem.param_names
    nw = int(n_walkers) if n_walkers else default_n_walkers(n)
    if sampler not in SAMPLER_REGISTRY:
        raise ValueError(f"unknown sampler {sampler!r}; available: {list(SAMPLER_REGISTRY)}")

    out = SAMPLER_REGISTRY[sampler]().run(
        problem, n_walkers=nw, n_steps=n_steps, burn=burn, seed=seed,
        init_jitter=init_jitter, init_from_pipeline=init_from_pipeline,
        moves=moves, progress=progress, store_log_prob=store_log_prob,
        n_processes=n_processes, pool_inputs=pool_inputs)

    # chain_y (nw, n_post, n) -> axis-space samples (apply ordered y->x)
    nwk, npost, _ = out.chain_y.shape
    flat_y = jnp.asarray(out.chain_y.reshape(-1, n))
    flat_x = np.asarray(jax.vmap(problem.y_to_x_full)(flat_y))
    samples_x = flat_x.reshape(nwk, npost, n)

    pipe_lo = jnp.asarray(problem.extras["pipe_lo"])
    pipe_hi = jnp.asarray(problem.extras["pipe_hi"])
    axis_log = jnp.asarray(problem.axis_log)
    flat_raw = np.asarray(jax.vmap(lambda x: axis_to_raw(x, pipe_lo, pipe_hi, axis_log))(jnp.asarray(flat_x)))
    samples_raw = flat_raw.reshape(nwk, npost, n)

    samples_physical = {names[i]: samples_x[..., i] for i in range(n)}
    samples_raw_named = {names[i]: samples_raw[..., i] for i in range(n)}

    diagnostics = compute_diagnostics(
        samples_physical, accept_prob=out.accept_fraction, num_warmup=burn,
        prior_spec=problem.prior_spec, ordering_notes=problem.ordering_notes)

    phys_bounds = tuple(
        (float(10.0 ** problem.lo_axis[i]) if problem.axis_log[i] else float(problem.lo_axis[i]),
         float(10.0 ** problem.hi_axis[i]) if problem.axis_log[i] else float(problem.hi_axis[i]))
        for i in range(n)
    )

    return MCMCResult(
        samples_physical=samples_physical, samples_raw=samples_raw,
        samples_raw_named=samples_raw_named,
        free_param_names=tuple(names), free_param_bounds=phys_bounds,
        free_param_uses_log=tuple(bool(b) for b in problem.axis_log),
        diagnostics=diagnostics, init_pipeline=pipeline,
        main_absorber_indices=tuple(int(i) for i in main_absorber_indices),
        sampler_name=out.name, n_walkers=nw, n_steps=n_steps, burn=burn,
        n_eval=out.n_eval, wall_s=out.wall_s, ordered_groups=problem.ordered_groups,
        log_prob=out.log_prob,
    )
