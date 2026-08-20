"""`mcmc_fit` — the public MCMC entry point (emcee, gradient-free)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .axis import axis_to_raw
from .diagnostics import compute_diagnostics
from .ordering import VelocityOrder
from .problem import build_problem
from .result import MCMCResult
from .sampler import SAMPLER_REGISTRY, default_n_walkers

__all__ = ["mcmc_fit"]


def _auto_velocity_ordering(pipeline):
    """Default ordering: one VelocityOrder per group of >=2 absorbers that share
    the same (z, v_lo, v_hi) and have a free v — i.e. the components produced by
    ``build_absorber_components``. Breaks the label-switching symmetry (measured:
    much better R-hat at zero throughput cost) without coupling physically
    unrelated absorbers (different z or a bespoke v window stay unordered)."""
    by_envelope: dict[tuple, list[int]] = {}
    for i, a in enumerate(pipeline.absorbers):
        if "v" in a.frozen_params:
            continue
        by_envelope.setdefault((a.z, a.v_lo, a.v_hi), []).append(i)
    groups = [VelocityOrder(tuple(idx)) for idx in by_envelope.values() if len(idx) >= 2]
    return groups or None


def mcmc_fit(pipeline, spectrum, windows, *,
             priors=None, ordering="auto",
             sampler="emcee",
             n_walkers=None, n_steps=2000, burn=500, seed=0, convergence=None,
             init_from_pipeline=True, init_jitter=0.3, moves="de",
             sample_continuum_loc=False,
             marginalize_continuum=False, continuum_prior=None, continuum_draws=200,
             main_absorber_indices=(0,),
             filter_fn=None, progress=True, store_log_prob=False,
             n_processes=None) -> MCMCResult:
    """Sample the posterior of a tahr pipeline with emcee.

    Bounds default to the model's hard bounds (inherited from the fitted pipeline);
    override per-parameter via ``priors`` (PriorSpec). Impose ordering with
    ``ordering=[VelocityOrder([...]), ColumnOrder("HI", [...])]``. Constraints are
    fully smooth (sigmoid box + ordered transform; no -inf), so acceptance stays
    high and the scheme is gradient-ready for future samplers.

    ``ordering="auto"`` (the default) applies a ``VelocityOrder`` to every group
    of >=2 free-``v`` absorbers sharing the same ``(z, v_lo, v_hi)`` — the
    label-switching fix for multi-component fits. Pass ``ordering=None`` (or
    ``()``) to sample unordered (reproduces pre-auto runs), or an explicit list
    to replace the automatic choice entirely.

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

    ``n_steps="auto"`` replaces the fixed step count with the windowed
    convergence controller (``tahr.mcmc.controller``): sample in windows, stop
    when max R̂ ≤ target AND min ESS ≥ target AND the chain exceeds
    ``tau_factor``·τ, or at the ``max_steps`` budget with an honest
    ``converged=False`` in ``diagnostics["controller"]``. ``burn`` is then
    auto-set to 2·τ (the passed value is ignored); tune via
    ``convergence=ConvergenceConfig(...)``.

    ``marginalize_continuum=True`` (opt-in) integrates the continuum knot
    COEFFICIENTS out of the posterior exactly under a Gaussian prior
    (``continuum_prior``, a :class:`tahr.ContinuumPrior`) — they leave the
    sampled space entirely (see ``tahr.linear_marginal``). ``continuum_draws``
    exact conditional-posterior draws of the coefficients are attached as
    ``MCMCResult.continuum_samples`` for plots/summaries. NOTE this replaces the
    old sigmoid-box coefficient prior with the Gaussian — a real prior change,
    which is why it is opt-in.
    """
    if isinstance(ordering, str):
        if ordering != "auto":
            raise ValueError(f"ordering must be 'auto', None, or a list of specs; got {ordering!r}")
        ordering = _auto_velocity_ordering(pipeline)
    problem = build_problem(pipeline, spectrum, windows, priors=priors, ordering=ordering,
                            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn,
                            marginalize_continuum=marginalize_continuum,
                            continuum_prior=continuum_prior)
    pool_inputs = None
    if n_processes and int(n_processes) > 1:
        from ._pool import make_build_inputs
        pool_inputs = make_build_inputs(
            pipeline, spectrum, windows, priors=priors, ordering=ordering,
            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn,
            marginalize_continuum=marginalize_continuum, continuum_prior=continuum_prior)
    n = problem.n_params
    names = problem.param_names
    nw = int(n_walkers) if n_walkers else default_n_walkers(n)
    if sampler not in SAMPLER_REGISTRY:
        raise ValueError(f"unknown sampler {sampler!r}; available: {list(SAMPLER_REGISTRY)}")

    out = SAMPLER_REGISTRY[sampler]().run(
        problem, n_walkers=nw, n_steps=n_steps, burn=burn, seed=seed,
        init_jitter=init_jitter, init_from_pipeline=init_from_pipeline,
        moves=moves, progress=progress, store_log_prob=store_log_prob,
        n_processes=n_processes, pool_inputs=pool_inputs, convergence=convergence)
    n_steps_eff = out.n_steps_run if out.n_steps_run is not None else int(n_steps)
    burn_eff = out.burn_used if out.burn_used is not None else int(burn)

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
        samples_physical, accept_prob=out.accept_fraction, num_warmup=burn_eff,
        prior_spec=problem.prior_spec, ordering_notes=problem.ordering_notes)
    if out.controller is not None:
        diagnostics["controller"] = out.controller

    # Marginalized continuum: exact conditional-posterior draws c | data, θ over a
    # thinned subset of the chain (each draw costs one forward evaluation).
    continuum_samples = None
    marg = problem.extras.get("marginal")
    if marg is not None and continuum_draws:
        rng = np.random.default_rng(int(seed) + 20_260_820)
        total = flat_x.shape[0]
        take = int(min(int(continuum_draws), total))
        pick = rng.choice(total, size=take, replace=False)
        n_c = len(marg["mu"])
        z = rng.standard_normal((take, n_c))
        draws = np.empty((take, n_c), dtype=np.float64)
        for i in range(take):
            draws[i] = np.asarray(
                marg["draw_c_from_x"](jnp.asarray(flat_x[pick[i]]), jnp.asarray(z[i])))
        continuum_samples = {name: draws[:, k] for k, name in enumerate(marg["coef_names"])}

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
        sampler_name=out.name, n_walkers=nw, n_steps=n_steps_eff, burn=burn_eff,
        n_eval=out.n_eval, wall_s=out.wall_s, ordered_groups=problem.ordered_groups,
        log_prob=out.log_prob,
        continuum_samples=continuum_samples,
    )
