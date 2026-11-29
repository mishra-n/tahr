"""`mcmc_fit` — the public MCMC entry point (emcee, gradient-free)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .axis import axis_to_raw
from .diagnostics import compute_diagnostics
from .ordering import VelocityOrder
from .problem import build_problem
from .result import MCMCResult
from .rowmap import RowMap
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
             sampler="emcee", backend="auto",
             n_walkers=None, n_steps=2000, burn=500, seed=0, convergence=None,
             init_y=None, init_y_names=None, convergence_prefix=None,
             init_from_pipeline=True, init_jitter=0.3, moves="de",
             sample_continuum_loc=True,
             marginalize_continuum=False, continuum_prior=None, continuum_draws=200,
             main_absorber_indices=(0,),
             filter_fn=None, progress=True, store_log_prob=False,
             n_processes=None, checkpoint_fn=None) -> MCMCResult:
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

    ``backend`` selects how the per-step batched log-posterior is evaluated:

    - ``"jax"`` — single-process ``jit(vmap(...))`` (walkers effectively
      serialized on CPU; the old default).
    - ``"pool"`` — a fork pool of single-threaded NumPy twin workers
      (``tahr.fastlike``), the measured route to using all cores (~10-25x
      steps/s at production ensembles). ``n_processes`` sets the pool size
      (default: all cores). The twin covers every continuum shape (marginalized
      or sampled coefficients, frozen or sampled knot locations); it raises only
      if a sampled parameter is not represented.
    - ``"auto"`` (default) — ``"pool"`` when the ensemble is large enough to
      amortize IPC (``n_walkers >= 96``) and the model is twin-compatible,
      else ``"jax"`` (with a warning naming the reason when it falls back).

    The legacy experimental ``n_processes``-with-``backend="jax"`` spawn pool
    of JAX workers still exists but is measured SLOWER than single-process
    (see [private notes]); prefer ``"pool"``.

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

    ``convergence_prefix`` (with ``n_steps="auto"``, for a CONTINUED chain): the earlier
    segments' post-burn physical samples, ``{name: (n_walkers, n_stored)}``. After every
    window the controller judges prefix + this run's post-burn chain with its own criteria
    (``controller.judge_merged``) and stops as soon as the MERGED chain is converged.

    For a :class:`tahr.JointPipeline` pass a sequence of spectra and a sequence of
    window sets (one per dataset): the log-likelihood is the sum over datasets, and
    both backends support it (the pool freezes one NumPy twin per dataset view).
    """
    if isinstance(ordering, str):
        if ordering != "auto":
            raise ValueError(f"ordering must be 'auto', None, or a list of specs; got {ordering!r}")
        ordering = _auto_velocity_ordering(pipeline)
    problem = build_problem(pipeline, spectrum, windows, priors=priors, ordering=ordering,
                            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn,
                            marginalize_continuum=marginalize_continuum,
                            continuum_prior=continuum_prior)
    from ..joint import is_joint
    pool_inputs = None
    if n_processes and int(n_processes) > 1 and is_joint(pipeline) and backend == "jax":
        raise NotImplementedError(
            "the experimental JAX spawn pool (backend='jax' with n_processes>1) does not "
            "support a JointPipeline; use backend='pool'")
    if n_processes and int(n_processes) > 1 and not is_joint(pipeline):
        from ._pool import make_build_inputs
        pool_inputs = make_build_inputs(
            pipeline, spectrum, windows, priors=priors, ordering=ordering,
            sample_continuum_loc=sample_continuum_loc, filter_fn=filter_fn,
            marginalize_continuum=marginalize_continuum, continuum_prior=continuum_prior)
    n = problem.n_params
    names = problem.param_names
    nw = int(n_walkers) if n_walkers else default_n_walkers(n)
    # Chain conversions y -> axis -> pipeline raw, traced ONCE per run at a fixed chunk
    # shape. The controller converts the growing post-burn chain after every window; a
    # fresh jax.vmap / jax.jit per window compiled a new executable each time and leaked
    # LLVM code mappings until vm.max_map_count ran out (J2339, 2026-10-24: 78 windows).
    # "eager" reproduces the un-jitted jax.vmap these sites always used, bit for bit.
    y_to_x_rows = RowMap(problem.y_to_x_full, n, mode="eager")
    _lo = jnp.asarray(problem.extras["pipe_lo"])
    _hi = jnp.asarray(problem.extras["pipe_hi"])
    _al = jnp.asarray(problem.axis_log)
    x_to_raw_rows = RowMap(lambda x: axis_to_raw(x, _lo, _hi, _al), n, mode="eager")
    if init_y is not None and init_y_names is not None and tuple(init_y_names) != tuple(names):
        # a warm start from a DIFFERENT model would silently scramble every walker
        missing = sorted(set(names) - set(init_y_names))
        extra = sorted(set(init_y_names) - set(names))
        raise ValueError(f"init_y was saved for different parameters (missing {missing[:5]}, "
                         f"extra {extra[:5]}, or a different order); refusing to warm-start")
    merged_check_fn = None
    if convergence_prefix is not None:
        if n_steps != "auto":
            raise ValueError("convergence_prefix needs n_steps='auto' (the convergence controller)")
        if set(convergence_prefix) != set(names):
            raise ValueError("convergence_prefix was saved for different parameters; cannot judge "
                             "the merged chain")
        from .controller import ConvergenceConfig, judge_merged
        cc = convergence or ConvergenceConfig()
        prefix = {k: np.asarray(convergence_prefix[k], dtype=float) for k in names}
        y_to_x = RowMap(problem.y_to_x_full, n, mode="jit")   # = jit(vmap), compiled once

        def _merged_diag(samples_named):
            return compute_diagnostics(samples_named, accept_prob=float("nan"), num_warmup=0,
                                       prior_spec=problem.prior_spec,
                                       ordering_notes=problem.ordering_notes)

        def merged_check_fn(chain_post):            # (n_stored_post, nw, n) y-space
            ns, nwk, _ = chain_post.shape
            x = y_to_x(chain_post.reshape(-1, n)).reshape(ns, nwk, n)
            merged = {k: np.concatenate([prefix[k], x[:, :, i].T], axis=1)
                      for i, k in enumerate(names)}
            return judge_merged(merged, cc, _merged_diag)
    if sampler not in SAMPLER_REGISTRY:
        raise ValueError(f"unknown sampler {sampler!r}; available: {list(SAMPLER_REGISTRY)}")

    if backend not in ("auto", "jax", "pool"):
        raise ValueError(f"backend must be 'auto', 'jax' or 'pool'; got {backend!r}")
    backend_obj = None
    backend_used = "jax"
    if backend == "pool" or (backend == "auto" and nw >= 96):
        try:
            from .backends import make_pool_backend
            backend_obj = make_pool_backend(problem, pipeline, spectrum, windows,
                                            n_processes=n_processes)
            backend_used = (f"fastlike-pool({backend_obj.start_method},"
                            f"{backend_obj.n_processes})")
        except NotImplementedError as exc:
            if backend == "pool":
                raise
            import warnings as _warnings
            _warnings.warn(f"backend='auto': falling back to jax — {exc}")

    # Per-window checkpoints (n_steps="auto" only): the controller hands over the post-burn
    # y-space chain and the ensemble state; convert them exactly as the final result below
    # is converted and pass the caller ``checkpoint_fn(samples_physical, samples_raw,
    # final_y, param_names, entry)`` -- samples (n_walkers, n_post) per name.
    ckpt = None
    if checkpoint_fn is not None and n_steps == "auto":
        def ckpt(chain_post, final_y, entry):          # chain_post (n_post, nw, n) y-space
            ns, nwk, _ = chain_post.shape
            fx = y_to_x_rows(np.transpose(chain_post, (1, 0, 2)).reshape(-1, n))
            fr = x_to_raw_rows(fx)
            sx, sr = fx.reshape(nwk, ns, n), fr.reshape(nwk, ns, n)
            checkpoint_fn({names[i]: sx[..., i] for i in range(n)}, sr, final_y,
                          tuple(names), entry)

    out = SAMPLER_REGISTRY[sampler]().run(
        problem, n_walkers=nw, n_steps=n_steps, burn=burn, seed=seed,
        init_jitter=init_jitter, init_from_pipeline=init_from_pipeline,
        moves=moves, progress=progress, store_log_prob=store_log_prob,
        n_processes=n_processes, pool_inputs=pool_inputs, convergence=convergence,
        log_prob_backend=backend_obj, init_y=init_y,
        **({"merged_check_fn": merged_check_fn} if merged_check_fn is not None else {}),
        **({"checkpoint_fn": ckpt} if ckpt is not None else {}))
    n_steps_eff = out.n_steps_run if out.n_steps_run is not None else int(n_steps)
    burn_eff = out.burn_used if out.burn_used is not None else int(burn)

    # chain_y (nw, n_post, n) -> axis-space samples (apply ordered y->x)
    nwk, npost, _ = out.chain_y.shape
    flat_x = y_to_x_rows(out.chain_y.reshape(-1, n))
    samples_x = flat_x.reshape(nwk, npost, n)
    flat_raw = x_to_raw_rows(flat_x)
    samples_raw = flat_raw.reshape(nwk, npost, n)

    samples_physical = {names[i]: samples_x[..., i] for i in range(n)}
    samples_raw_named = {names[i]: samples_raw[..., i] for i in range(n)}

    diagnostics = compute_diagnostics(
        samples_physical, accept_prob=out.accept_fraction, num_warmup=burn_eff,
        prior_spec=problem.prior_spec, ordering_notes=problem.ordering_notes)
    if out.controller is not None:
        diagnostics["controller"] = out.controller
    diagnostics["backend"] = backend_used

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
        final_y=out.final_y,
    )
