"""The restricted evaluation (tahr.restricted) IS the full-grid model at the likelihood
pixels -- not an approximation of it.

``RestrictedPlan`` evaluates tau only at the chunk pixels within a kernel half-width of
a likelihood pixel, convolves per run of nearby likelihood pixels, and builds each
marginal design-matrix column from its own piece. Every check below compares it with
the full-grid operator the LM and the JAX log-likelihood used before
(``AbsorptionPipeline._call_chunked`` / ``linear_marginal.model_affine_parts``), on
the chunk geometries the NumPy twin's column plan is tested on: both pad modes, a
wide chunk setting a global max_chunk_len far beyond the narrow chunks, a trailing
chunk that overruns the grid, a continuum piece reaching a chunk's last pixel ("edge"
fill term), sampled knot locations, wave offsets, and likelihood pixels in no chunk.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tahr.restricted as R
from tahr import AbsorptionPipeline, IdentityLSF, LineWindowSet, build_gaussian_lsf
from tahr.fit import _flatten_trainable, _unflatten_trainable
from tahr.linear_marginal import continuum_affine_parts, model_affine_parts
from tahr.lsf import InstrumentLSF
from tahr.mcmc.problem import likelihood_pixel_mask
from tahr.restricted import build_restricted_plan
from tahr.waveoffset import build_wave_offset

from tahr.tests.test_fastlike import (  # noqa: E402  (shared model builders)
    _RESTRICTED_CASES, _abs, _parity_case, _piece, _spectrum_for,
)

# Model values are O(1) (continuum-normalized); summation order inside a convolution
# and the once-in-NumPy kernel normalization differ from the scan at ~1e-16.
_ATOL = 1e-12

CASES = sorted(_RESTRICTED_CASES) + ["chunked_mixed_kinds", "chunked_sampledcont",
                                     "chunked_derived_prior", "identity_marg_locs",
                                     "identity_thermal_colorder"]


def _case(name):
    if name in _RESTRICTED_CASES:
        return _RESTRICTED_CASES[name]()
    return _parity_case(name)


def _perturbed(pipe, seed, scale=0.05):
    """The pipeline with every inexact leaf moved by a random raw-space step, so the
    comparison is not only at the (smooth, evenly spaced) initial knots."""
    tr, st = eqx.partition(pipe, eqx.is_inexact_array)
    flat = np.asarray(_flatten_trainable(tr))
    rng = np.random.default_rng(seed)
    return eqx.combine(_unflatten_trainable(
        jnp.asarray(flat + scale * rng.standard_normal(flat.shape)), tr), st)


def _full_model_at_sel(m, wave, sel):
    w = jnp.asarray(wave)
    full = m._call_chunked(w) if isinstance(m.lsf, InstrumentLSF) else m(w)
    return np.asarray(full)[sel]


def _full_affine_at_sel(m, wave, sel):
    w = jnp.asarray(wave)
    chunked = isinstance(m.lsf, InstrumentLSF)
    m0, M = model_affine_parts(
        m, w, chunk_idx=jnp.asarray(m.lsf.chunk_indices_flat) if chunked else None,
        lsf_base=m.lsf(jnp.zeros(w.shape[0])))
    return np.asarray(m0)[sel], np.asarray(M)[:, sel].T


@pytest.mark.parametrize("name", CASES)
def test_plan_matches_full_grid_model(name):
    _, pipe, spec, win = _case(name)
    sel = np.flatnonzero(likelihood_pixel_mask(spec, win))
    plan = build_restricted_plan(pipe.lsf, spec.wave_aa, sel, pipe.continuum)
    assert plan is not None, "the plan declined a standard geometry"
    assert plan.identity == isinstance(pipe.lsf, IdentityLSF)
    if not plan.identity:
        # the point of it: far fewer tau evaluations than chunk pixels
        assert plan.eval_idx.size < len(pipe.lsf.chunk_indices_flat)
    for seed in range(3):
        m = pipe if seed == 0 else _perturbed(pipe, seed)
        got = np.asarray(plan.model_at_sel(m))
        ref = _full_model_at_sel(m, spec.wave_aa, sel)
        assert np.max(np.abs(got - ref)) <= _ATOL
        if pipe.continuum is not None:
            m0, M = (np.asarray(a) for a in plan.affine_parts_at_sel(m))
            m0_ref, M_ref = _full_affine_at_sel(m, spec.wave_aa, sel)
            assert M.shape == M_ref.shape
            assert np.max(np.abs(m0 - m0_ref)) <= _ATOL
            assert np.max(np.abs(M - M_ref)) <= _ATOL
            assert np.any(M_ref != 0.0)


@pytest.mark.parametrize("name", [c for c in CASES if not c.startswith("identity")])
def test_plan_operator_on_random_inputs(name):
    """The plan's LSF and column operators on ARBITRARY inputs: random transmission on
    every chunk pixel (not only at E -- the values at chunk pixels outside E must not
    reach a likelihood pixel) and the continuum basis at the current knots."""
    _, pipe, spec, win = _case(name)
    lsf = pipe.lsf
    sel = np.flatnonzero(likelihood_pixel_mask(spec, win))
    plan = build_restricted_plan(lsf, spec.wave_aa, sel, pipe.continuum)
    idx = np.asarray(lsf.chunk_indices_flat)
    pos_E = np.searchsorted(idx, plan.eval_idx)
    assert np.array_equal(idx[pos_E], plan.eval_idx)          # E is made of chunk pixels
    rng = np.random.default_rng(7)
    n = len(spec.wave_aa)
    for _ in range(3):
        z = rng.uniform(0.2, 1.2, idx.size)
        ref = np.asarray(lsf(jnp.ones(n).at[idx].set(z)))[sel]
        got = np.asarray(plan.lsf_at_sel(jnp.asarray(z[pos_E])))
        assert np.max(np.abs(got - ref)) <= _ATOL
        if pipe.continuum is None:
            continue
        # columns: M_k = LSF(S0(e * B_k)) - LSF(0) with e random on every chunk pixel
        _, B = continuum_affine_parts(pipe.continuum, jnp.asarray(spec.wave_aa[idx]))
        base = lsf(jnp.zeros(n))
        M_ref = np.stack([np.asarray(lsf(jnp.zeros(n).at[idx].set(z * B[:, k])) - base)[sel]
                          for k in range(B.shape[1])], axis=1)
        _, M = plan.affine_parts_from_tau(pipe, jnp.asarray(-np.log(z[pos_E])))
        assert np.max(np.abs(np.asarray(M) - M_ref)) <= _ATOL


def _lya_wave():
    return np.linspace(1205.0, 1226.0, 1400)


@pytest.mark.parametrize("pad", ["constant", "edge"])
def test_likelihood_pixels_outside_every_chunk(pad):
    """The LSF built from a SUBSET of the fit windows: likelihood pixels in no chunk
    pass through as 1.0 (0 in a column), exactly as on the full grid."""
    wave = _lya_wave()
    w_all = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    w_lsf = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-150.0, vmax=150.0)
    lsf = build_gaussian_lsf(wave, w_lsf, fwhm_kms=25.0, grouping_delta_aa=0.2,
                             pad_mode=pad)
    cont = _piece(wave, (1.03, 0.98, 1.02, 0.99, 1.01))
    from tahr import ContinuumMosaic
    pipe = AbsorptionPipeline(absorbers=(_abs("turb_frac", v=-30.0),),
                              continuum=ContinuumMosaic(pieces=(cont,)), lsf=lsf)
    spec = _spectrum_for(pipe, wave, 3)
    sel = np.flatnonzero(likelihood_pixel_mask(spec, w_all))
    plan = build_restricted_plan(lsf, wave, sel, pipe.continuum)
    assert plan.n_nochunk > 0
    np.testing.assert_allclose(np.asarray(plan.model_at_sel(pipe)),
                               _full_model_at_sel(pipe, wave, sel), rtol=0, atol=_ATOL)
    m0, M = plan.affine_parts_at_sel(pipe)
    m0_ref, M_ref = _full_affine_at_sel(pipe, wave, sel)
    np.testing.assert_allclose(np.asarray(m0), m0_ref, rtol=0, atol=_ATOL)
    np.testing.assert_allclose(np.asarray(M), M_ref, rtol=0, atol=_ATOL)


def test_wave_offsets_shift_tau_only():
    wave = _lya_wave()
    win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_gaussian_lsf(wave, win, fwhm_kms=20.0)
    off = build_wave_offset("blue_dv", 1200.0, 1215.0, dv_init=7.0)
    from tahr import ContinuumMosaic
    pipe = AbsorptionPipeline(absorbers=(_abs("turb_frac", v=-30.0),),
                              continuum=ContinuumMosaic(
                                  pieces=(_piece(wave, (1.03, 0.98, 1.02, 0.99, 1.01)),)),
                              lsf=lsf, wave_offsets=(off,))
    spec = _spectrum_for(pipe, wave, 4)
    sel = np.flatnonzero(likelihood_pixel_mask(spec, win))
    plan = build_restricted_plan(lsf, wave, sel, pipe.continuum)
    m0, M = plan.affine_parts_at_sel(pipe)
    m0_ref, M_ref = _full_affine_at_sel(pipe, wave, sel)
    np.testing.assert_allclose(np.asarray(m0), m0_ref, rtol=0, atol=_ATOL)
    np.testing.assert_allclose(np.asarray(M), M_ref, rtol=0, atol=_ATOL)


def test_plan_declines_what_it_does_not_cover(monkeypatch):
    wave = _lya_wave()
    win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-500.0, vmax=500.0)
    lsf = build_gaussian_lsf(wave, win, fwhm_kms=20.0)
    sel = np.flatnonzero(win.to_pixel_mask(wave))
    assert build_restricted_plan(lsf, wave, sel) is not None
    # overlapping chunks (never built by _merge_overlapping_chunks, but representable)
    s0, e0 = lsf.chunk_starts[0], lsf.chunk_stops[0]
    overl = InstrumentLSF(
        kernels=lsf.kernels * 2, kernel_lengths=lsf.kernel_lengths * 2,
        chunk_starts=(s0, s0 + 5), chunk_stops=(e0, e0), n_wave=lsf.n_wave,
        max_chunk_len=lsf.max_chunk_len, chunk_indices_flat=lsf.chunk_indices_flat)
    assert build_restricted_plan(overl, wave, sel) is None
    assert build_restricted_plan(lsf, wave, sel[::-1]) is None          # unsorted
    assert build_restricted_plan(lsf, wave, sel[:0]) is None            # empty
    assert build_restricted_plan(lsf, wave[:-1], sel) is None           # wrong grid
    assert build_restricted_plan(object(), wave, sel) is None           # unknown LSF
    assert build_restricted_plan(IdentityLSF(), wave, sel).identity
    monkeypatch.setattr(R, "ENABLED", False)
    assert build_restricted_plan(lsf, wave, sel) is None


@pytest.mark.parametrize("name", ["chunked_marg_constant", "chunked_marg_edge",
                                  "chunked_end_of_grid_edge", "chunked_sampledcont",
                                  "chunked_mixed_kinds", "dla_knots3_edge",
                                  "cgm_knots2_constant"])
def test_jax_log_posterior_unchanged(name, monkeypatch):
    """build_problem on the restricted path vs the full-grid path: |d logp| <= 1e-9 at
    y_init, and the same ĉ / chol L.

    At random, badly fitting points of the box (sum r^2 ~ 1e4-6e4) the tolerance is
    1e-12 |logp| instead. That is not the plan's error: the optical depth itself is
    reproducible across XLA compilations only to ~1e-11 relative (evaluated on the
    restricted pixel set vs on every chunk pixel, the SAME elementwise code rounds
    nu - nu0 differently near line centre, and that cancellation amplifies an ulp), and
    the likelihood multiplies each pixel's model rounding by its residual."""
    new, pipe, spec, win = _case(name)
    marg = new.extras["marginal"] is not None
    monkeypatch.setattr(R, "ENABLED", False)
    ref, *_ = _case(name)                      # same seeded builder, full-grid path
    rng = np.random.default_rng(11)
    ys = [np.asarray(new.y_init)] + [np.asarray(new.y_init) + 0.3 * rng.standard_normal(
        new.n_params) for _ in range(4)]
    for i, y in enumerate(ys):
        a = float(new.log_posterior_from_y(jnp.asarray(y)))
        b = float(ref.log_posterior_from_y(jnp.asarray(y)))
        assert np.isfinite(b)
        tol = 1e-9 if i == 0 else max(1e-9, 1e-12 * abs(b))
        assert abs(a - b) <= tol, (i, a, b, a - b)
    if marg:
        for y in ys[:2]:
            x = new.y_to_x_full(jnp.asarray(y))
            c_new, L_new = new.extras["marginal"]["conditional_c_from_x"](x)
            c_ref, L_ref = ref.extras["marginal"]["conditional_c_from_x"](x)
            np.testing.assert_allclose(np.asarray(c_new), np.asarray(c_ref), rtol=0,
                                       atol=1e-10)
            np.testing.assert_allclose(np.asarray(L_new), np.asarray(L_ref), rtol=1e-10)


@pytest.mark.parametrize("name", ["chunked_marg_edge", "chunked_end_of_grid"])
def test_full_grid_forward_first_built_inside_jit(name, monkeypatch):
    """The marginal problem builds LSF(0) lazily (only the full-grid forward and the
    fallback need it). Its first use inside a trace must still give the concrete array:
    jit(forward) on a fresh problem == forward of the full-grid reference problem. (A
    wrong or leaked LSF(0) is an O(0.1) error at the chunk edges or a tracer error; the
    1e-10 tolerance only absorbs jit-vs-eager rounding of tau near line centre.)"""
    new, *_ = _case(name)
    monkeypatch.setattr(R, "ENABLED", False)
    ref, *_ = _case(name)
    x = jnp.asarray(new.x_init)
    got = np.asarray(jax.jit(new.forward_from_x)(x))           # first build: traced
    np.testing.assert_allclose(got, np.asarray(ref.forward_from_x(x)), rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(new.forward_from_x(x)), got, rtol=0, atol=1e-10)
