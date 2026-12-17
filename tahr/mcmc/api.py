"""`mcmc_fit` — the public MCMC entry point (emcee, gradient-free)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .axis import axis_to_raw
from .diagnostics import compute_diagnostics, gate_diagnostics
from .ordering import VelocityOrder
from .problem import build_problem
from .result import MCMCResult
from .rowmap import RowMap
from .sampler import SAMPLER_REGISTRY, default_n_walkers, moves_label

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

    Every free parameter is sampled on its *axis* (log10 for column densities and
    temperatures, linear otherwise) inside a box, through a smooth unconstrained
    map: a sigmoid per parameter plus an ordered (stick-breaking) transform for
    each ordering group, with the exact Jacobian. Nothing returns ``-inf`` inside
    the box (the one exception is a derived ``(T, b_NT)`` prior, which is zero
    outside its stated support), so acceptance stays high and the same target
    suits gradient-based samplers.

    Parameters
    ----------
    pipeline : AbsorptionPipeline or JointPipeline
        The model, usually the fitted pipeline from :func:`tahr.least_squares_fit`.
        Its parameter values seed the walkers (``init_from_pipeline``), its hard
        bounds are the default prior box, and its frozen parameters stay fixed.
    spectrum : Spectrum, or sequence of Spectrum
        Observed data; one per dataset for a :class:`tahr.JointPipeline`.
    windows : LineWindowSet, or sequence of LineWindowSet
        Fit windows (one set per dataset for a joint pipeline). A pixel enters the
        likelihood when it lies inside a window and has a finite ``sigma > 0``.
    priors : PriorSpec, optional
        Per-parameter prior shapes and bounds, and optionally a prior on the
        derived ``(T, b_NT)`` of ``turb_frac`` absorbers. Default: flat on each
        parameter's axis within the pipeline's hard bounds (log-uniform in N and
        T, uniform otherwise).
    ordering : "auto", None, or sequence of ordering specs, default "auto"
        ``"auto"`` applies a :class:`VelocityOrder` to every group of two or more
        free-``v`` absorbers that share the same ``(z, v_lo, v_hi)`` (the
        components :func:`tahr.build_absorber_components` makes), which breaks
        their label-switching symmetry. ``None`` or ``()`` samples unordered. An
        explicit list of :class:`VelocityOrder`, :class:`ColumnOrder` or
        :class:`GenericOrder` replaces the automatic choice entirely.
    sampler : str, default "emcee"
        Key into ``SAMPLER_REGISTRY``; ``"emcee"`` is the only sampler.
    backend : {"auto", "jax", "pool", "threads"}, default "auto"
        How the batched log-posterior is evaluated each step; see Notes.
    n_walkers : int, optional
        Ensemble size. Default ``max(32, 2 * n_params + 2)``.
    n_steps : int or "auto", default 2000
        Total sampler steps including burn-in, or ``"auto"`` for the windowed
        convergence controller (see Notes).
    burn : int, default 500
        Steps discarded from the start of a fixed-length run. Ignored with
        ``n_steps="auto"``, where the burn-in is set to twice the measured
        autocorrelation time.
    seed : int, default 0
        Seeds the initial ensemble and the conditional continuum draws (see Notes
        on reproducibility).
    convergence : ConvergenceConfig, optional
        Stopping rule for ``n_steps="auto"``; default ``ConvergenceConfig()``.
    init_y : array, shape ``(n_walkers, n_params)``, optional
        Starting ensemble in the unconstrained sampling space, e.g. a previous
        result's ``final_y`` to continue that chain. Takes precedence over
        ``init_from_pipeline``. ``burn`` still applies; pass ``burn=0`` to keep
        every step of a continued fixed-length run.
    init_y_names : sequence of str, optional
        Parameter names ``init_y`` was saved for (a previous result's
        ``free_param_names``). If given and not identical, in order, to this
        problem's names, a ``ValueError`` is raised instead of silently
        scrambling the walkers.
    convergence_prefix : dict, optional
        For a continued chain with ``n_steps="auto"`` only: the earlier segments'
        post-burn samples, ``{name: (n_walkers, n_stored)}`` on the sampling axis,
        keyed by exactly this problem's parameter names. After every window the
        controller judges prefix + this run's post-burn chain with its own
        criteria and stops as soon as the MERGED chain is converged.
    init_from_pipeline : bool, default True
        With no ``init_y``: True starts the walkers in a Gaussian ball around the
        pipeline's current values (projected strictly inside the box and any
        ordering or derived-broadening support); False centres the ball on
        ``y = 0``, the middle of every unordered parameter's box.
    init_jitter : float, default 0.3
        Standard deviation of that ball in the unconstrained (logit) coordinates.
    moves : {"de", "de-snooker316", "stretch"}, None, or emcee moves, default "de"
        ``"de"`` is a blend of 80% ``DEMove`` (differential evolution) and 20%
        ``StretchMove``, which leaves fewer walkers stuck than ``DEMove`` alone. ``"de-snooker316"``
        is the blend with 20% ``DESnookerMove`` that ``"de"`` meant before 0.2.0;
        the snooker move of emcee <= 3.1.6 biases posteriors too narrow, so use it
        only to reproduce an old chain. ``"stretch"`` or ``None`` gives emcee's
        default ``StretchMove``; any other value is passed to emcee unchanged. The
        moves used are recorded in ``diagnostics["moves"]``.
    sample_continuum_loc : bool, default True
        Sample free continuum knot locations (one ordered group per piece, on the
        physical wavelength axis). False holds them at their pipeline values.
    marginalize_continuum : bool, default False
        Integrate the continuum knot coefficients out analytically instead of
        sampling them; see Notes. Requires a pipeline with a continuum.
    continuum_prior : ContinuumPrior, optional
        Gaussian prior on the coefficients when ``marginalize_continuum=True``.
        Default ``ContinuumPrior()``. Ignored otherwise.
    continuum_draws : int, default 200
        Number of exact conditional-posterior draws of the marginalized
        coefficients attached as ``MCMCResult.continuum_samples`` (one forward
        model evaluation each, at randomly chosen post-burn samples). 0 skips
        them.
    main_absorber_indices : sequence of int, default (0,)
        Absorbers the plotting helpers treat as the system of interest (e.g. the
        default corner-plot parameters). Stored on the result; does not affect
        sampling.
    filter_fn : pytree of bool, optional
        Equinox filter selecting the trainable leaves of ``pipeline``. Default:
        every inexact array leaf, minus each absorber's frozen parameters. It must
        agree with the pipeline's parameter registry.
    progress : bool, default True
        Show emcee's progress bar and the controller's per-window lines.
    store_log_prob : bool, default False
        Keep the post-burn log-posterior of every sample as
        ``MCMCResult.log_prob``, shape ``(n_walkers, n_post)``.
    n_processes : int, optional
        Pool size for ``backend="pool"``, or number of threads for
        ``backend="threads"`` (default: all cores). With
        ``backend="jax"`` and a value > 1, an experimental pool of JAX
        worker processes is used instead (slower than a single process;
        single-dataset pipelines only).
    checkpoint_fn : callable, optional
        With ``n_steps="auto"`` only: called after every window as
        ``checkpoint_fn(samples_physical, samples_raw, final_y, param_names,
        entry)``, with the post-burn chain so far converted exactly as the final
        result, the ensemble's current state and the window's controller record.
        A failing checkpoint is reported and does not stop the run.

    Returns
    -------
    MCMCResult
        Post-burn samples on the sampling axis and in the pipeline's raw space,
        convergence diagnostics, the sampling box, and the final ensemble state.

    Notes
    -----
    **Backends.** ``"jax"`` evaluates ``jit(vmap(log_posterior))`` in one process
    (walkers effectively serialized on CPU; sharded with ``pmap`` across several
    JAX devices if present). ``"pool"`` freezes the model into a NumPy twin
    (``tahr.fastlike``) and fans each half-ensemble out to a fork pool of
    single-threaded workers, the measured route to using all cores (~10-25x the
    steps per second for large ensembles). The twin covers every continuum shape
    (marginalized or sampled coefficients, frozen or sampled knot locations) and
    raises only if a sampled parameter is not represented; it is checked against
    the JAX log-posterior when it is built. ``"auto"`` picks ``"pool"`` when the
    ensemble is large enough to amortize the inter-process traffic
    (``n_walkers >= 96``) and the model is twin-compatible, else ``"jax"``, with a
    warning that names the reason when it falls back. ``"threads"`` (opt-in) evaluates
    the twin's formulas in one compiled call on threads, with a faster and more
    accurate Voigt function (``TAHR_FASTLIKE_VOIGT=numba`` keeps the pool's one). It
    repeats a random sample of its evaluations with the NumPy twin while the chain runs
    and stops with an error if they ever differ by more than rounding; the record is in
    ``diagnostics["likelihood_check"]``. Models it does not cover use the pool, with a
    warning.

    **Convergence.** With ``n_steps="auto"`` the sampler runs in windows; after
    each it estimates the autocorrelation time τ, discards ``2·τ`` as burn-in and
    stops when max R̂ ≤ ``rhat_target`` (over ``rhat_params`` if set), min bulk
    ESS ≥ ``ess_target`` and the chain is longer than ``tau_factor·τ``, or at the
    ``max_steps`` / ``max_wall_s`` budget with ``converged=False``. The full
    record is in ``diagnostics["controller"]``; R̂ and ESS of the returned chain
    are always in ``diagnostics``. Walkers of one ensemble are correlated, so R̂
    alone is optimistic, which is why the τ criterion is also required.

    **Continuum marginalization.** With ``marginalize_continuum=True`` the
    coefficients leave the sampled space and are integrated out exactly under the
    Gaussian ``continuum_prior`` (see :mod:`tahr.linear_marginal`); this replaces
    the flat coefficient box of the sampled case, so it is a different prior,
    which is why it is opt-in. Exact draws of ``c | data, θ`` are attached for
    plots and summaries (``continuum_draws``).

    **Joint pipelines.** For a :class:`tahr.JointPipeline` pass a sequence of
    spectra and a sequence of window sets (one per dataset): the log-likelihood is
    the sum over datasets, and both backends support it (the pool freezes one
    NumPy twin per dataset view).

    **Reproducibility.** ``seed`` fixes the initial ensemble, the continuum
    draws and emcee's proposal generator, so the same inputs and ``seed`` give
    the same chain on the same machine and library versions. (Before 0.2.0 the
    proposals came from NumPy's global random state.) The process-pool backend
    evaluates the same log-posterior, so the chain does not depend on
    ``n_processes``; parallel floating-point reductions can still differ in the
    last bits between machines.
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
    # LLVM code mappings until vm.max_map_count ran out (on a 136-parameter chain, after
    # 78 windows).
    # "eager" reproduces an un-jitted jax.vmap at these sites, bit for bit.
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
            return judge_merged(merged, cc, _merged_diag if cc.check_spacing is None else gate_diagnostics)
    if sampler not in SAMPLER_REGISTRY:
        raise ValueError(f"unknown sampler {sampler!r}; available: {list(SAMPLER_REGISTRY)}")

    if backend not in ("auto", "jax", "pool", "threads"):
        raise ValueError(f"backend must be 'auto', 'jax', 'pool' or 'threads'; got {backend!r}")
    backend_obj = None
    backend_used = "jax"
    threads_refused = None
    if backend == "threads":
        from .backends import make_thread_backend     # a wrong value at the start raises LikelihoodMismatch
        try:
            backend_obj = make_thread_backend(problem, pipeline, spectrum, windows,
                                              n_threads=n_processes)
            backend_used = f"fastlike-threads({backend_obj.n_processes},voigt={backend_obj.voigt})"
        except NotImplementedError as exc:
            import warnings as _warnings
            _warnings.warn(f"backend='threads': using the process pool instead — {exc}")
            backend = "pool"
            threads_refused = f"{type(exc).__name__}: {exc}"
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
            if hasattr(backend_obj, "report"):         # what the self-check has seen up to here
                entry = {**entry, "likelihood_check": backend_obj.report()}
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
    if hasattr(backend_obj, "report"):
        diagnostics["likelihood_check"] = backend_obj.report()
    if threads_refused is not None:
        diagnostics["threads_refused"] = threads_refused
    diagnostics["moves"] = moves_label(moves)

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
