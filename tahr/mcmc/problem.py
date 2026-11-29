"""Build a `SamplingProblem` (log-posterior + transforms) from a pipeline.

`build_problem` takes a pipeline, a `Spectrum` and a `LineWindowSet` (or one of each
per dataset for a `JointPipeline`), inherits hard bounds from the pipeline, applies
per-parameter priors and ordering constraints, and exposes the JAX log-posterior the
sampler walks together with the maps between its coordinate systems.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..bijectors import monotone_increasing, monotone_increasing_inv
from ..fit import _apply_absorber_freezes, _flatten_trainable, _unflatten_trainable
from ..lsf import IdentityLSF, InstrumentLSF
from ..pipeline import AbsorptionPipeline
from .axis import (
    axis_to_raw, log_jacobian_y_to_x, physical_bounds_to_axis, raw_to_axis, x_to_y, y_to_x,
)
from .ordering import (
    OrderedGroup, ordered_logjac_group, ordered_x_to_y_group, ordered_y_to_x_group,
    plain_logjac_idx, resolve_ordering,
)
from .parameters import ParamRegistry, build_registry
from .priors import PriorSpec

__all__ = ["SamplingProblem", "build_problem"]

_LN10 = float(np.log(10.0))


@dataclass(frozen=True)
class SamplingProblem:
    """Everything a sampler needs: the target density and its coordinate maps.

    Three coordinate systems appear. *raw* is the pipeline's own unconstrained
    parameter space (what :func:`tahr.least_squares_fit` moves). *x* is the
    sampling axis: log10 of the physical value where ``axis_log`` is True (column
    densities, temperatures), the physical value otherwise. *y* is unbounded: a
    sigmoid per parameter maps it onto ``(lo_axis, hi_axis)``, and each ordered
    group uses an ordered (stick-breaking) transform instead. Samplers walk y.

    Attributes
    ----------
    registry : ParamRegistry
        Every pipeline parameter in flat order, and which of them are sampled.
    n_params : int
        Number of sampled parameters.
    param_names : tuple of str
        Sampled parameter names, in sampling order (e.g. ``"absorber_0_N_HI"``).
    lo_axis, hi_axis : ndarray, shape ``(n_params,)``
        The sampling box on the x axis (prior bounds; within the pipeline's hard
        bounds).
    axis_log : ndarray of bool, shape ``(n_params,)``
        True where x is log10 of the physical value. Fixed by the pipeline.
    prior_log : ndarray of bool, shape ``(n_params,)``
        True where the prior is flat in log (Jeffreys), False where flat in the
        physical value. Where it differs from ``axis_log`` an analytic correction
        is added to the log-posterior.
    ordered_groups : tuple of OrderedGroup
        Ordering constraints, including one automatic group per continuum piece
        whose knot locations are sampled.
    ordering_notes : tuple of str
        Human-readable notes on how the ordering was resolved.
    prior_spec : dict of str -> str
        Human-readable prior per parameter (e.g. ``"Uniform(-50, 50)"``), plus
        entries for derived ``(T, b_NT)`` priors.
    x_init, y_init : ndarray, shape ``(n_params,)``
        Starting point taken from the pipeline, strictly inside the box (by 0.1%
        of its width), ordered within each group and inside any derived-broadening
        support; in x and y coordinates.
    forward_from_x : callable
        ``x -> model flux`` on the full spectrum grid (a list, one per dataset,
        for a joint pipeline). With a marginalized continuum the conditional-mean
        continuum is used.
    log_likelihood_from_x : callable
        Jitted ``x -> log L`` (Gaussian; exact marginal likelihood when the
        continuum is marginalized).
    log_posterior_from_y : callable
        Jitted ``y -> log posterior`` up to a constant: log-likelihood + log
        Jacobian of y -> x + prior terms. ``-inf`` outside a derived-broadening
        support, finite everywhere else.
    y_to_x_full : callable
        ``y -> x`` for all sampled parameters, ordered groups included.
    init_pipeline : AbsorptionPipeline or JointPipeline
        The pipeline the problem was built from.
    extras : dict
        ``"pipe_lo"`` / ``"pipe_hi"`` (pipeline hard bounds of the sampled
        parameters, physical units; they define the x -> raw map),
        ``"sampled_idx"`` (positions of the sampled parameters in the full flat
        vector) and ``"marginal"`` (None, or the marginalized-continuum helpers:
        coefficient names, prior mean and sigma, and conditional-draw functions).
    derived_broadening : tuple
        Derived ``(T, b_NT)`` prior terms from ``PriorSpec.broadening``; empty if
        none.
    log_jacobian_from_y : callable or None
        ``y -> log|dx/dy|``. Exposed so the prior can be sampled without the
        likelihood (to validate the change of variables) and so the nested
        sampler can refuse what it cannot represent.
    log_prior_from_x : callable or None
        ``x -> log prior`` relative to a prior flat on the x axis (shape
        corrections plus derived-broadening terms).
    """

    registry: ParamRegistry
    n_params: int
    param_names: tuple[str, ...]
    lo_axis: np.ndarray
    hi_axis: np.ndarray
    axis_log: np.ndarray
    prior_log: np.ndarray
    ordered_groups: tuple
    ordering_notes: tuple[str, ...]
    prior_spec: dict[str, str]
    x_init: np.ndarray
    y_init: np.ndarray
    forward_from_x: Callable
    log_likelihood_from_x: Callable
    log_posterior_from_y: Callable
    y_to_x_full: Callable
    init_pipeline: AbsorptionPipeline
    extras: dict[str, Any]
    # DerivedBroadeningPrior terms, if PriorSpec.broadening was given; empty
    # otherwise.
    derived_broadening: tuple = ()
    # Exposed so the prior can be sampled WITHOUT the likelihood (the test that
    # actually validates the change-of-variables Jacobian) and so nested.py can
    # refuse what it cannot represent.
    log_jacobian_from_y: Callable | None = None
    log_prior_from_x: Callable | None = None


def _clip_inward(v, lo, hi, use_log, frac=1e-3):
    """Clip into (lo, hi) leaving a small margin, so the point is strictly inside.

    Exactly on the edge is legal for the prior (the support check is inclusive)
    but leaves no room for the walker jitter that follows.
    """
    if use_log:
        llo, lhi = math.log(lo), math.log(hi)
        pad = frac * (lhi - llo)
        return math.exp(min(max(math.log(max(v, 1e-300)), llo + pad), lhi - pad))
    pad = frac * (hi - lo)
    return min(max(v, lo + pad), hi - pad)


def _project_into_support(b_ref, f_turb, term):
    """Move (b_ref, f_turb) into a DerivedBroadeningPrior's (T, b_NT) rectangle.

    Via the exact inverse map, so a point already inside is returned unchanged
    (to round-off) and a point outside lands just inside the nearest edge.
    """
    c2 = term.thermal_b_coef * term.thermal_b_coef
    T = (1.0 - f_turb) * b_ref * b_ref * term.ref_mass_amu / c2
    b_NT = b_ref * math.sqrt(max(f_turb, 0.0))
    T = _clip_inward(T, term.T_lo, term.T_hi, term.T_log)
    b_NT = _clip_inward(b_NT, term.bNT_lo, term.bNT_hi, term.bNT_log)
    b2 = c2 * T / term.ref_mass_amu + b_NT * b_NT
    return math.sqrt(b2), b_NT * b_NT / b2


def build_problem(pipeline, spectrum, windows, *, priors=None, ordering=None,
                  sample_continuum_loc=True, filter_fn=None,
                  marginalize_continuum=False, continuum_prior=None) -> SamplingProblem:
    """Log-posterior + transforms for ``pipeline`` on ``spectrum`` over ``windows``.

    For a :class:`tahr.JointPipeline` pass sequences of spectra and window sets (one
    per dataset); the log-likelihood is the sum over datasets, each evaluated on
    ``pipeline.view(k)``. Everything downstream consumes the returned
    :class:`SamplingProblem` and is unaffected."""
    from ..joint import as_dataset_lists, has_continuum, is_joint
    joint = is_joint(pipeline)
    if joint:
        spectra, windows_list = as_dataset_lists(pipeline, spectrum, windows)
    if marginalize_continuum and not has_continuum(pipeline):
        raise ValueError("marginalize_continuum=True requires a pipeline with a continuum")
    registry = build_registry(pipeline, sample_continuum_loc=sample_continuum_loc,
                              exclude_continuum_coef=marginalize_continuum)
    if registry.n_sampled == 0:
        raise ValueError("build_problem: no free parameters to sample.")
    resolved = (priors or PriorSpec()).resolve(registry, pipeline)

    # pipeline (hard) bounds drive axis<->raw; resolved bounds define the sampling box
    pipe_lo = registry.lo_phys
    pipe_hi = registry.hi_phys
    axis_log = resolved.axis_log
    prior_log = resolved.prior_log
    lo_axis, hi_axis = physical_bounds_to_axis(resolved.lo_phys, resolved.hi_phys, axis_log)

    ordered_groups, notes = resolve_ordering(ordering, registry, lo_axis, hi_axis)

    # --- continuum knot locations: sampled on the PHYSICAL axis, one ordered
    # group per piece (see tahr.mcmc.parameters docstring). The joint softplus-
    # cumsum map to knot_loc_raw is inverted per evaluation; the ordered
    # transform supplies the exact Jacobian, so no extra prior terms appear. ---
    _loc_grp: list[tuple] = []      # (sampled idx, entry idx, dom_lo, dom_hi)
    if registry.loc_groups:
        sampled_pos = {int(e): k for k, e in enumerate(registry.sampled)}
        user_covered: set[int] = set()
        for g in ordered_groups:
            user_covered.update(int(i) for i in g.indices)
        extra_groups = []
        for lg in registry.loc_groups:
            s_idx = [sampled_pos.get(int(i)) for i in lg.entry_indices]
            if any(si is None for si in s_idx):
                continue                                   # locations not sampled
            overlap = set(s_idx) & user_covered
            if overlap:
                raise ValueError(
                    "continuum knot locations are auto-ordered per piece; remove "
                    f"them from user ordering groups (sampled indices {sorted(overlap)})")
            lo_g = float(np.min(lo_axis[list(s_idx)]))
            hi_g = float(np.max(hi_axis[list(s_idx)]))
            extra_groups.append(OrderedGroup(
                indices=tuple(int(i) for i in s_idx), lo=lo_g, hi=hi_g))
            _loc_grp.append((tuple(int(i) for i in s_idx),
                             tuple(int(i) for i in lg.entry_indices),
                             float(lg.lo), float(lg.hi)))
        if extra_groups:
            ordered_groups = tuple(ordered_groups) + tuple(extra_groups)
            notes = list(notes) + [
                f"continuum: {len(extra_groups)} piece location group(s) "
                "auto-ordered on the physical wavelength axis"]

    # --- trainable/static partition + full raw init vector ---
    if filter_fn is None:
        filter_fn = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
        filter_fn = _apply_absorber_freezes(filter_fn, pipeline)
    trainable, static = eqx.partition(pipeline, filter_fn)
    init_full = np.asarray(_flatten_trainable(trainable))
    sampled_idx = np.array(registry.sampled, dtype=int)
    if init_full.size != len(registry.entries):
        # registry walks the same flat order as _flatten_trainable; guard anyway
        raise RuntimeError(
            f"flat/registry mismatch: flat={init_full.size}, entries={len(registry.entries)}")

    pipe_lo_j, pipe_hi_j = jnp.asarray(pipe_lo), jnp.asarray(pipe_hi)
    axis_log_j = jnp.asarray(axis_log)
    prior_log_j = jnp.asarray(prior_log)
    lo_axis_j, hi_axis_j = jnp.asarray(lo_axis), jnp.asarray(hi_axis)
    init_full_j = jnp.asarray(init_full)
    sampled_idx_j = jnp.asarray(sampled_idx)
    trainable_template = trainable
    _grp = [(jnp.asarray(g.indices), float(g.lo), float(g.hi)) for g in ordered_groups]

    _loc_grp_j = [(jnp.asarray(s, dtype=int), dlo, dhi)
                  for (s, _e, dlo, dhi) in _loc_grp]

    def _sep_positions(p, lo_d, hi_d):
        # Extreme ordered-transform proposals can collapse adjacent knots; the
        # cubic-spline basis then explodes (~1/h² second derivatives) and the
        # marginal Cholesky loses positive-definiteness to rounding (NaN).
        # Enforce a minimum gap of 1e-3 x domain: continuum nodes closer than
        # 0.1% of their piece are physically meaningless, the basis stays
        # well-conditioned, and all sane states are untouched (the projection
        # only reshapes a corner the sampler rejects anyway).
        d = 1e-3 * (hi_d - lo_d)
        n = p.shape[0]
        i = jnp.arange(n, dtype=p.dtype)
        p0 = jnp.clip(p, lo_d + d, hi_d - d)
        p1 = jax.lax.cummax(p0 - i * d) + i * d          # gaps >= d
        return jnp.minimum(p1, hi_d - d * (n - i))       # capped, gaps preserved

    def _build_model(x_sampled):
        sampled_raws = axis_to_raw(x_sampled, pipe_lo_j, pipe_hi_j, axis_log_j)
        # loc entries: the elementwise map is wrong for the joint monotone
        # parameterization — overwrite with the exact closed-form inverse
        # (positions live on the piece DOMAIN regardless of prior narrowing)
        for s_idx_j, dlo, dhi in _loc_grp_j:
            pos = _sep_positions(x_sampled[s_idx_j], dlo, dhi)
            sampled_raws = sampled_raws.at[s_idx_j].set(
                monotone_increasing_inv(pos, dlo, dhi))
        raws_full = init_full_j.at[sampled_idx_j].set(sampled_raws)
        return eqx.combine(_unflatten_trainable(raws_full, trainable_template), static)

    if not joint:
        dl = _dataset_likelihood(spectrum, windows, pipeline.lsf, pipeline.continuum,
                                 marginalize_continuum=marginalize_continuum,
                                 continuum_prior=continuum_prior)

        def forward_from_x(x_sampled):
            # Public forward model over the FULL spectrum grid (for plotting/diagnostics;
            # in marginal mode with the conditional-MEAN continuum plugged in).
            return dl["forward"](_build_model(x_sampled))

        @jax.jit
        def log_likelihood_from_x(x_sampled):
            return dl["loglike"](_build_model(x_sampled))

        marginal_extras = None
        if marginalize_continuum:
            from ..linear_marginal import draw_conditional_c

            @jax.jit
            def conditional_c_from_x(x_sampled):
                """(ĉ, chol_L) of the exact conditional posterior c | data, θ."""
                return dl["cond_c"](_build_model(x_sampled))

            def draw_c_from_x(x_sampled, z_normal):
                chat, L = conditional_c_from_x(x_sampled)
                return draw_conditional_c(chat, L, z_normal)

            marginal_extras = {
                "coef_names": dl["coef_names"],
                "mu": dl["mu"],
                "sigma_c": dl["sigma_c"],
                "conditional_c_from_x": conditional_c_from_x,
                "draw_c_from_x": draw_c_from_x,
                # (m0_S, M_S) on the masked pixels: model(θ, c)_S = m0_S + M_S @ c.
                # Used by tests (joint-vs-marginal agreement) and backend parity.
                "masked_parts_from_x": jax.jit(
                    lambda x_sampled: dl["masked_parts"](_build_model(x_sampled))),
            }
    else:
        # tahr.JointPipeline: one likelihood per dataset on its view, SUMMED. The
        # marginal is block-diagonal across datasets (each continuum touches only its
        # own pixels), so per-dataset marginalization is exact.
        piece_offs = pipeline.piece_offsets()
        dls = [
            _dataset_likelihood(
                spectra[k], windows_list[k], pipeline.lsfs[k], pipeline.continua[k],
                marginalize_continuum=bool(marginalize_continuum
                                           and pipeline.continua[k] is not None),
                continuum_prior=continuum_prior, piece_offset=piece_offs[k])
            for k in range(pipeline.n_datasets)]

        def forward_from_x(x_sampled):
            """Per-dataset full-grid models (a list, in dataset order)."""
            m = _build_model(x_sampled)
            return [dl["forward"](m.view(k)) for k, dl in enumerate(dls)]

        @jax.jit
        def log_likelihood_from_x(x_sampled):
            m = _build_model(x_sampled)
            total = 0.0
            for k, dl in enumerate(dls):
                total = total + dl["loglike"](m.view(k))
            return total

        marginal_extras = None
        marg_k = [k for k, dl in enumerate(dls) if dl["marginal"]]
        if marginalize_continuum and marg_k:
            from ..linear_marginal import draw_conditional_c

            @jax.jit
            def conditional_c_from_x(x_sampled):
                """Concatenated ĉ and the BLOCK-DIAGONAL Cholesky factor (exact: the
                datasets' continua are independent given θ)."""
                m = _build_model(x_sampled)
                hats, Ls = [], []
                for k in marg_k:
                    chat_k, L_k = dls[k]["cond_c"](m.view(k))
                    hats.append(chat_k)
                    Ls.append(L_k)
                return jnp.concatenate(hats), jax.scipy.linalg.block_diag(*Ls)

            def draw_c_from_x(x_sampled, z_normal):
                chat, L = conditional_c_from_x(x_sampled)
                return draw_conditional_c(chat, L, z_normal)

            marginal_extras = {
                "coef_names": tuple(nm for k in marg_k for nm in dls[k]["coef_names"]),
                "mu": np.concatenate([dls[k]["mu"] for k in marg_k]),
                "sigma_c": np.concatenate([dls[k]["sigma_c"] for k in marg_k]),
                "conditional_c_from_x": conditional_c_from_x,
                "draw_c_from_x": draw_c_from_x,
                # per dataset (None where that dataset has no marginalized continuum);
                # what the NumPy twin freezes dataset by dataset
                "per_dataset": [
                    ({"mu": dl["mu"], "sigma_c": dl["sigma_c"],
                      "coef_names": dl["coef_names"]} if dl["marginal"] else None)
                    for dl in dls],
            }

    def y_to_x_full(y):
        x = y_to_x(y, lo_axis_j, hi_axis_j)
        for gi, lo_g, hi_g in _grp:
            x = x.at[gi].set(ordered_y_to_x_group(y[gi], lo_g, hi_g))
        return x

    def _logjac_full(y):
        lj = log_jacobian_y_to_x(y, lo_axis_j, hi_axis_j)
        for gi, lo_g, hi_g in _grp:
            lj = lj - plain_logjac_idx(y[gi], lo_g, hi_g) + ordered_logjac_group(y[gi], lo_g, hi_g)
        return lj

    def _prior_correction(x):
        # convert the baseline (flat-on-axis) prior to the requested shape
        lin_on_log = jnp.where(axis_log_j & (~prior_log_j), _LN10 * x, 0.0)
        log_on_lin = jnp.where((~axis_log_j) & prior_log_j, -jnp.log(jnp.abs(x) + 1e-300), 0.0)
        return jnp.sum(lin_on_log + log_on_lin)

    # Priors stated on the derived (T, b_NT); see fastlike/broadening_prior.py.
    # Nothing to subtract from the baseline: b_ref and f_turb are flat on a linear
    # axis (prior_log is forced False for them in priors.resolve), so their
    # baseline contribution to _prior_correction is identically zero and this
    # term simply IS their prior.
    _derived = resolved.derived_broadening
    if _derived:
        from ..fastlike.broadening_prior import derived_log_prior as _dlp

        def _derived_prior(x):
            return _dlp(_derived, x, jnp)
    else:
        def _derived_prior(x):
            return 0.0

    def _log_prior_from_x(x):
        return _prior_correction(x) + _derived_prior(x)

    @jax.jit
    def log_posterior_from_y(y):
        x = y_to_x_full(y)
        dp = _derived_prior(x)
        base = log_likelihood_from_x(x) + _logjac_full(y) + _prior_correction(x)
        # -inf must WIN over whatever the likelihood returns. The numpy twin
        # short-circuits the Voigt in the dead region, so a NaN from the model
        # there (nan + -inf = nan) would silently break backend parity.
        return jnp.where(jnp.isfinite(dp), base + dp, -jnp.inf)

    # --- init from the pipeline (axis space), feasible w.r.t. ordering ---
    x_init = raw_to_axis(init_full[sampled_idx], pipe_lo, pipe_hi, axis_log)
    for (s_idx, e_idx, dlo, dhi) in _loc_grp:
        # loc axis = physical positions via the joint forward map
        x_init[list(s_idx)] = np.asarray(monotone_increasing(
            jnp.asarray(init_full[list(e_idx)]), dlo, dhi))
    eps = 1e-3
    x_init = np.clip(x_init, lo_axis + eps * (hi_axis - lo_axis), hi_axis - eps * (hi_axis - lo_axis))
    for g in ordered_groups:
        idx = list(g.indices)
        x_init[idx] = np.sort(x_init[idx])     # ascending -> feasible for the ordered transform
    # A derived (T, b_NT) prior is exactly zero outside its rectangle, and the
    # sampling box is a strict ENCLOSURE of that rectangle -- so a least-squares
    # optimum can sit legally in the box yet at -inf prior. Project it back in,
    # or every walker seeded from it starts dead (sampler.py asserts on this).
    for _t in resolved.derived_broadening:
        x_init[[_t.i_b_ref, _t.i_f_turb]] = _project_into_support(
            x_init[_t.i_b_ref], x_init[_t.i_f_turb], _t)
    y_init = np.array(x_to_y(jnp.asarray(x_init), lo_axis_j, hi_axis_j), float)
    for g in ordered_groups:
        idx = list(g.indices)
        y_init[idx] = np.asarray(ordered_x_to_y_group(jnp.asarray(x_init[idx]), g.lo, g.hi))

    return SamplingProblem(
        registry=registry, n_params=registry.n_sampled, param_names=registry.names,
        lo_axis=lo_axis, hi_axis=hi_axis, axis_log=axis_log, prior_log=prior_log,
        ordered_groups=ordered_groups, ordering_notes=tuple(notes), prior_spec=resolved.prior_spec,
        x_init=x_init, y_init=y_init,
        forward_from_x=forward_from_x, log_likelihood_from_x=log_likelihood_from_x,
        log_posterior_from_y=log_posterior_from_y, y_to_x_full=y_to_x_full,
        init_pipeline=pipeline,
        extras={"pipe_lo": pipe_lo, "pipe_hi": pipe_hi, "sampled_idx": sampled_idx,
                "marginal": marginal_extras},
        derived_broadening=resolved.derived_broadening,
        log_jacobian_from_y=_logjac_full, log_prior_from_x=_log_prior_from_x,
    )


def likelihood_pixel_mask(spectrum, windows) -> np.ndarray:
    """Pixels that enter the MCMC log-likelihood: inside a fit window AND with a finite
    sigma > 0.

    A pixel with a non-finite or non-positive sigma is excluded outright, exactly as
    :func:`tahr.least_squares_fit` gives it weight 0. (Keeping such pixels with a
    placeholder sigma would pull the model toward whatever flux the loader left
    there.) Shared by the JAX likelihood and the fastlike twin
    (:func:`tahr.mcmc.backends.freeze_model_spec`) so the two cannot drift apart."""
    sigma = np.asarray(spectrum.sigma, np.float64)
    good = np.isfinite(sigma) & (sigma > 0)
    return np.asarray(windows.to_pixel_mask(spectrum.wave_aa), dtype=bool) & good


def _dataset_likelihood(spectrum, windows, lsf, continuum, *, marginalize_continuum,
                        continuum_prior, piece_offset=0) -> dict:
    """Log-likelihood closures for ONE dataset, as functions of a built pipeline ``m``
    (an :class:`AbsorptionPipeline`, or a :class:`tahr.JointPipeline` view).

    Returns ``{"loglike", "forward", "marginal"}`` plus, in marginal mode,
    ``"cond_c"``, ``"masked_parts"``, ``"mu"``, ``"sigma_c"``, ``"coef_names"``.
    The closures are not jitted: the caller jits the composition over x."""
    use_chunked = isinstance(lsf, InstrumentLSF)
    wave_jax = jnp.asarray(np.asarray(spectrum.wave_aa, np.float64))
    sigma_np = np.asarray(spectrum.sigma, np.float64)
    # Bad-sigma pixels are dropped by the mask; the placeholders (sigma 1.0, flux 0.0
    # outside the mask) only keep the discarded entries of the full-grid branch finite,
    # so a NaN there cannot leak into a gradient through jnp.where.
    sigma_clean = np.where(np.isfinite(sigma_np) & (sigma_np > 0), sigma_np, 1.0)
    sigma_jax = jnp.asarray(sigma_clean)
    mask_np = likelihood_pixel_mask(spectrum, windows)
    mask_jax = jnp.asarray(mask_np)
    flux_jax = jnp.asarray(np.where(mask_np, np.asarray(spectrum.flux, np.float64), 0.0))

    # Windowed likelihood: with no LSF convolution (IdentityLSF) the model is per-pixel,
    # so the likelihood only needs the in-window pixels — evaluate the (expensive) Voigt
    # there instead of over the whole spectrum (off-window pixels contribute 0 to the
    # masked sum anyway, so the value is identical). InstrumentLSF already restricts work
    # to its chunks via `_call_chunked`, so this only helps the no-LSF path; it's a no-op
    # when the mask covers all (or no) pixels.
    window_eval = bool(
        isinstance(lsf, IdentityLSF) and mask_np.any() and not mask_np.all()
    )
    if window_eval:
        _sel = np.flatnonzero(mask_np)
        wave_eval = jnp.asarray(spectrum.wave_aa[_sel].astype(np.float64))
        flux_eval = jnp.asarray(spectrum.flux[_sel].astype(np.float64))
        sigma_eval = jnp.asarray(sigma_clean[_sel])
    _HALF_LN_2PI = 0.5 * float(np.log(2 * np.pi))
    n_wave_ll = int(len(spectrum.wave_aa))

    # Restricted evaluation (tahr.restricted): the chunked model at the likelihood
    # pixels only -- tau at the chunk pixels within a kernel half-width of one, the
    # LSF per run, marginal columns per piece. Exact; None where it declines the
    # geometry, and then the full-grid path below runs. (The no-LSF non-marginal case
    # keeps `window_eval`, which is already restricted.)
    from ..restricted import build_restricted_plan
    sel_np = np.flatnonzero(mask_np)
    plan = (build_restricted_plan(lsf, spectrum.wave_aa, sel_np,
                                  continuum if marginalize_continuum else None)
            if (use_chunked or marginalize_continuum) else None)
    sel_j = jnp.asarray(sel_np)

    if not marginalize_continuum:
        def forward(m):
            return m._call_chunked(wave_jax) if use_chunked else m(wave_jax)

        if plan is not None:
            flux_S1 = jnp.asarray(np.asarray(spectrum.flux, np.float64)[sel_np])
            sigma_S1 = jnp.asarray(sigma_clean[sel_np])

            def loglike(m):
                model = plan.model_at_sel(m)
                ll = -0.5 * ((model - flux_S1) / sigma_S1) ** 2 - jnp.log(sigma_S1) - _HALF_LN_2PI
                # Reduced over the full-grid-shaped array, as the full-grid path does, so
                # the summation order is the same and only the model's own rounding can
                # differ between the two.
                return jnp.sum(jnp.zeros(n_wave_ll, ll.dtype).at[sel_j].set(ll))

            return {"loglike": loglike, "forward": forward, "marginal": False}

        def loglike(m):
            if window_eval:
                model = m(wave_eval)  # Voigt evaluated only at in-window pixels
                ll = -0.5 * ((model - flux_eval) / sigma_eval) ** 2 - jnp.log(sigma_eval) - _HALF_LN_2PI
                return jnp.sum(ll)
            model = m._call_chunked(wave_jax) if use_chunked else m(wave_jax)
            ll = -0.5 * ((model - flux_jax) / sigma_jax) ** 2 - jnp.log(sigma_jax) - _HALF_LN_2PI
            return jnp.sum(jnp.where(mask_jax, ll, 0.0))

        return {"loglike": loglike, "forward": forward, "marginal": False}

    # --- exact continuum-coefficient marginalization (see tahr.linear_marginal) ---
    from ..linear_marginal import (
        ContinuumPrior, continuum_prior_arrays, marginal_loglike, model_affine_parts,
    )

    mu_np, sigma_c_np, coef_names = continuum_prior_arrays(
        continuum, continuum_prior or ContinuumPrior(), piece_offset=piece_offset)
    mu_j, sigma_c_j = jnp.asarray(mu_np), jnp.asarray(sigma_c_np)
    flux_S = jnp.asarray(np.asarray(spectrum.flux, np.float64)[sel_np])
    inv_var_S = jnp.asarray(1.0 / sigma_clean[sel_np] ** 2)
    n_wave = int(len(spectrum.wave_aa))
    chunk_idx_j = jnp.asarray(lsf.chunk_indices_flat) if use_chunked else None
    _lsf_base = []

    def _marginal_parts_full(m):
        if not _lsf_base:
            # LSF affine constant: LSF(0) — θ-independent (pad-fill contribution only).
            # Built on first use (the full-grid forward, or the fallback), concretely
            # even when that use is inside a trace.
            with jax.ensure_compile_time_eval():
                _lsf_base.append(jnp.asarray(lsf(jnp.zeros(n_wave, dtype=jnp.float64))))
        return model_affine_parts(m, wave_jax, chunk_idx=chunk_idx_j,
                                  lsf_base=_lsf_base[0])

    def masked_parts(m):
        if plan is not None:
            return plan.affine_parts_at_sel(m)
        m0_full, M_rows = _marginal_parts_full(m)
        return m0_full[sel_j], M_rows[:, sel_j].T    # (m,), (m, n_c)

    def loglike(m):
        m0_S, M_S = masked_parts(m)
        ll, _, _ = marginal_loglike(flux_S - m0_S, M_S, inv_var_S, mu_j, sigma_c_j)
        return ll

    def cond_c(m):
        m0_S, M_S = masked_parts(m)
        _, chat, L = marginal_loglike(flux_S - m0_S, M_S, inv_var_S, mu_j, sigma_c_j)
        return chat, L

    def forward(m):
        # Full-grid model with the conditional-MEAN continuum coefficients
        # plugged in (the natural point model for plotting in marginal mode).
        m0_full, M_rows = _marginal_parts_full(m)
        _, chat, _ = marginal_loglike(
            flux_S - m0_full[sel_j], M_rows[:, sel_j].T, inv_var_S, mu_j, sigma_c_j)
        return m0_full + M_rows.T @ chat

    return {"loglike": loglike, "forward": forward, "marginal": True,
            "cond_c": cond_c, "masked_parts": masked_parts,
            "mu": mu_np, "sigma_c": sigma_c_np, "coef_names": coef_names}
