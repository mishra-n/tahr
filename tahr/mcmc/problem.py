"""Build a `SamplingProblem` (log-posterior + transforms) from a real pipeline.

This is the validated prototype `build_problem` with the synthetic-data/caching
stripped out: it takes a real `Spectrum` + `LineWindowSet`, inherits hard bounds
from the pipeline, applies per-parameter priors and ordering constraints, and
exposes the JAX log-posterior the sampler walks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..fit import _apply_absorber_freezes, _flatten_trainable, _unflatten_trainable
from ..lsf import IdentityLSF, InstrumentLSF
from ..pipeline import AbsorptionPipeline
from .axis import (
    axis_to_raw, log_jacobian_y_to_x, physical_bounds_to_axis, raw_to_axis, x_to_y, y_to_x,
)
from .ordering import (
    ordered_logjac_group, ordered_x_to_y_group, ordered_y_to_x_group, plain_logjac_idx,
    resolve_ordering,
)
from .parameters import ParamRegistry, build_registry
from .priors import PriorSpec

__all__ = ["SamplingProblem", "build_problem"]

_LN10 = float(np.log(10.0))


@dataclass(frozen=True)
class SamplingProblem:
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


def build_problem(pipeline, spectrum, windows, *, priors=None, ordering=None,
                  sample_continuum_loc=False, filter_fn=None,
                  marginalize_continuum=False, continuum_prior=None) -> SamplingProblem:
    if marginalize_continuum and pipeline.continuum is None:
        raise ValueError("marginalize_continuum=True requires a pipeline with a continuum")
    registry = build_registry(pipeline, sample_continuum_loc=sample_continuum_loc,
                              exclude_continuum_coef=marginalize_continuum)
    if registry.n_sampled == 0:
        raise ValueError("build_problem: no free parameters to sample.")
    resolved = (priors or PriorSpec()).resolve(registry)

    # pipeline (hard) bounds drive axis<->raw; resolved bounds define the sampling box
    pipe_lo = registry.lo_phys
    pipe_hi = registry.hi_phys
    axis_log = resolved.axis_log
    prior_log = resolved.prior_log
    lo_axis, hi_axis = physical_bounds_to_axis(resolved.lo_phys, resolved.hi_phys, axis_log)

    ordered_groups, notes = resolve_ordering(ordering, registry, lo_axis, hi_axis)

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

    use_chunked = isinstance(pipeline.lsf, InstrumentLSF)
    wave_jax = jnp.asarray(np.asarray(spectrum.wave_aa, np.float64))
    flux_jax = jnp.asarray(np.asarray(spectrum.flux, np.float64))
    sigma_np = np.asarray(spectrum.sigma, np.float64)
    sigma_clean = np.where(np.isfinite(sigma_np) & (sigma_np > 0), sigma_np, 1.0)
    sigma_jax = jnp.asarray(sigma_clean)
    mask_np = np.asarray(windows.to_pixel_mask(spectrum.wave_aa), dtype=bool)
    mask_jax = jnp.asarray(mask_np)

    # Windowed likelihood: with no LSF convolution (IdentityLSF) the model is per-pixel,
    # so the likelihood only needs the in-window pixels — evaluate the (expensive) Voigt
    # there instead of over the whole spectrum (off-window pixels contribute 0 to the
    # masked sum anyway, so the value is identical). InstrumentLSF already restricts work
    # to its chunks via `_call_chunked`, so this only helps the no-LSF path; it's a no-op
    # when the mask covers all (or no) pixels.
    window_eval = bool(
        isinstance(pipeline.lsf, IdentityLSF) and mask_np.any() and not mask_np.all()
    )
    if window_eval:
        _sel = np.flatnonzero(mask_np)
        wave_eval = jnp.asarray(spectrum.wave_aa[_sel].astype(np.float64))
        flux_eval = jnp.asarray(spectrum.flux[_sel].astype(np.float64))
        sigma_eval = jnp.asarray(sigma_clean[_sel])
    _HALF_LN_2PI = 0.5 * float(np.log(2 * np.pi))

    pipe_lo_j, pipe_hi_j = jnp.asarray(pipe_lo), jnp.asarray(pipe_hi)
    axis_log_j = jnp.asarray(axis_log)
    prior_log_j = jnp.asarray(prior_log)
    lo_axis_j, hi_axis_j = jnp.asarray(lo_axis), jnp.asarray(hi_axis)
    init_full_j = jnp.asarray(init_full)
    sampled_idx_j = jnp.asarray(sampled_idx)
    trainable_template = trainable
    _grp = [(jnp.asarray(g.indices), float(g.lo), float(g.hi)) for g in ordered_groups]

    def _build_model(x_sampled):
        sampled_raws = axis_to_raw(x_sampled, pipe_lo_j, pipe_hi_j, axis_log_j)
        raws_full = init_full_j.at[sampled_idx_j].set(sampled_raws)
        return eqx.combine(_unflatten_trainable(raws_full, trainable_template), static)

    marginal_extras = None
    if not marginalize_continuum:
        def forward_from_x(x_sampled):
            # Public forward model over the FULL spectrum grid (for plotting/diagnostics).
            m = _build_model(x_sampled)
            return m._call_chunked(wave_jax) if use_chunked else m(wave_jax)

        @jax.jit
        def log_likelihood_from_x(x_sampled):
            m = _build_model(x_sampled)
            if window_eval:
                model = m(wave_eval)  # Voigt evaluated only at in-window pixels
                ll = -0.5 * ((model - flux_eval) / sigma_eval) ** 2 - jnp.log(sigma_eval) - _HALF_LN_2PI
                return jnp.sum(ll)
            model = m._call_chunked(wave_jax) if use_chunked else m(wave_jax)
            ll = -0.5 * ((model - flux_jax) / sigma_jax) ** 2 - jnp.log(sigma_jax) - _HALF_LN_2PI
            return jnp.sum(jnp.where(mask_jax, ll, 0.0))
    else:
        # --- exact continuum-coefficient marginalization (see tahr.linear_marginal) ---
        from ..linear_marginal import (
            ContinuumPrior, continuum_prior_arrays, draw_conditional_c,
            marginal_loglike, model_affine_parts,
        )

        mu_np, sigma_c_np, coef_names = continuum_prior_arrays(
            pipeline.continuum, continuum_prior or ContinuumPrior())
        mu_j, sigma_c_j = jnp.asarray(mu_np), jnp.asarray(sigma_c_np)
        sel_np = np.flatnonzero(mask_np)
        sel_j = jnp.asarray(sel_np)
        flux_S = jnp.asarray(np.asarray(spectrum.flux, np.float64)[sel_np])
        inv_var_S = jnp.asarray(1.0 / sigma_clean[sel_np] ** 2)
        n_wave = int(len(spectrum.wave_aa))
        chunk_idx_j = jnp.asarray(pipeline.lsf.chunk_indices_flat) if use_chunked else None
        # LSF affine constant: LSF(0) — θ-independent (pad-fill contribution only).
        lsf_base = jnp.asarray(pipeline.lsf(jnp.zeros(n_wave, dtype=jnp.float64)))

        def _marginal_parts_full(m):
            return model_affine_parts(m, wave_jax, chunk_idx=chunk_idx_j,
                                      lsf_base=lsf_base)

        def _masked_parts(x_sampled):
            m = _build_model(x_sampled)
            m0_full, M_rows = _marginal_parts_full(m)
            return m0_full[sel_j], M_rows[:, sel_j].T    # (m,), (m, n_c)

        @jax.jit
        def log_likelihood_from_x(x_sampled):
            m0_S, M_S = _masked_parts(x_sampled)
            ll, _, _ = marginal_loglike(flux_S - m0_S, M_S, inv_var_S, mu_j, sigma_c_j)
            return ll

        @jax.jit
        def conditional_c_from_x(x_sampled):
            """(ĉ, chol_L) of the exact conditional posterior c | data, θ."""
            m0_S, M_S = _masked_parts(x_sampled)
            _, chat, L = marginal_loglike(flux_S - m0_S, M_S, inv_var_S, mu_j, sigma_c_j)
            return chat, L

        def draw_c_from_x(x_sampled, z_normal):
            chat, L = conditional_c_from_x(x_sampled)
            return draw_conditional_c(chat, L, z_normal)

        def forward_from_x(x_sampled):
            # Full-grid model with the conditional-MEAN continuum coefficients
            # plugged in (the natural point model for plotting in marginal mode).
            m = _build_model(x_sampled)
            m0_full, M_rows = _marginal_parts_full(m)
            _, chat, _ = marginal_loglike(
                flux_S - m0_full[sel_j], M_rows[:, sel_j].T, inv_var_S, mu_j, sigma_c_j)
            return m0_full + M_rows.T @ chat

        marginal_extras = {
            "coef_names": coef_names,
            "mu": mu_np,
            "sigma_c": sigma_c_np,
            "conditional_c_from_x": conditional_c_from_x,
            "draw_c_from_x": draw_c_from_x,
            # (m0_S, M_S) on the masked pixels: model(θ, c)_S = m0_S + M_S @ c.
            # Used by tests (joint-vs-marginal agreement) and backend parity.
            "masked_parts_from_x": jax.jit(_masked_parts),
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

    @jax.jit
    def log_posterior_from_y(y):
        x = y_to_x_full(y)
        return log_likelihood_from_x(x) + _logjac_full(y) + _prior_correction(x)

    # --- init from the pipeline (axis space), feasible w.r.t. ordering ---
    x_init = raw_to_axis(init_full[sampled_idx], pipe_lo, pipe_hi, axis_log)
    eps = 1e-3
    x_init = np.clip(x_init, lo_axis + eps * (hi_axis - lo_axis), hi_axis - eps * (hi_axis - lo_axis))
    for g in ordered_groups:
        idx = list(g.indices)
        x_init[idx] = np.sort(x_init[idx])     # ascending -> feasible for the ordered transform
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
    )
