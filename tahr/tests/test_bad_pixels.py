"""Bad pixels (sigma = inf / NaN / <= 0) inside a fit window contribute NOTHING to the
MCMC log-likelihood, on both backends -- exactly as least_squares_fit gives them weight 0.

REGRESSION: the JAX likelihood (tahr/mcmc/problem.py) and the fastlike twin
(tahr/mcmc/backends.py) once replaced a bad sigma by 1.0 and kept the pixel, so every bad
pixel in a window pulled the model toward whatever flux the loader left there (0 for a
non-finite flux, or an airglow-contaminated value in a geocoronal O I 1302-1306 region).

The reference is the SAME data with each bad pixel carved out of the windows instead:
the pipeline (and its LSF, built from the uncarved windows) is shared, so the two
likelihoods must agree to rounding in every branch -- identity-LSF in-window evaluation,
the full-grid masked sum of a chunked LSF, and the marginalized continuum.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    ContinuumPrior,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_gaussian_lsf,
    build_voigt_absorber,
    least_squares_fit,
    piece_from_spectrum,
)
from tahr.bijectors import bounded_inv
from tahr.mcmc.problem import build_problem, likelihood_pixel_mask
from tahr.windows import LineWindow

C_KMS = 299792.458
WAVE = np.linspace(1208.0, 1223.0, 700)
WINDOWS = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400.0, vmax=400.0)
_BOUNDS = {"N_HI": (1e12, 1e17), "v": (-200.0, 200.0), "b_HI": (2.0, 60.0)}

# (pixel velocity in km/s, bad sigma, flux the loader left there). Core + both wings,
# every flavour of bad sigma, and fluxes that would dominate the likelihood if the pixel
# leaked in with sigma = 1 (7.0) or poison it outright (NaN).
BAD = ((-180.0, np.inf, 0.0), (-25.0, np.nan, 7.0), (5.0, 0.0, np.nan),
       (60.0, -0.02, 0.4), (250.0, np.inf, 1.3))


def _absorber(v, logN, b):
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "per_ion_total", "b_initial": {"HI": b}},
        N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_BOUNDS)


def _continuum():
    p = piece_from_spectrum(
        Spectrum.from_arrays(WAVE, np.ones_like(WAVE), np.full_like(WAVE, 0.01)),
        rest_wavelength_aa=1215.67, z=0.0,
        velocity_domain_kms=(-500.0, 500.0), n_interior_knots=3)
    raw = bounded_inv(jnp.asarray([1.03, 0.98, 1.02, 0.99, 1.01]),
                      *[float(b) for b in p.coef_bounds])
    return ContinuumMosaic(pieces=(eqx.tree_at(lambda q: q.knot_coef_raw, p, raw),))


def _case(lsf_kind, marginal):
    lsf = (IdentityLSF() if lsf_kind == "identity"
           else build_gaussian_lsf(WAVE, WINDOWS, fwhm_kms=12.0, pad_mode="constant"))
    pipe = AbsorptionPipeline(absorbers=(_absorber(-30.0, 13.9, 22.0), _absorber(40.0, 13.4, 30.0)),
                              continuum=_continuum() if marginal else None, lsf=lsf)
    clean = np.asarray(pipe(jnp.asarray(WAVE)) if lsf_kind == "identity"
                       else pipe._call_chunked(jnp.asarray(WAVE)))
    sigma = np.full_like(WAVE, 0.02)
    flux = clean + np.random.default_rng(5).normal(0.0, sigma)

    lam0 = float(WINDOWS.catalog.lookup("HI_1215").lam0_aa)
    v_pix = (WAVE / lam0 - 1.0) * C_KMS
    idx = np.array([int(np.argmin(np.abs(v_pix - v))) for v, _, _ in BAD])
    flux_bad, sigma_bad = flux.copy(), sigma.copy()
    for i, (_, s, f) in zip(idx, BAD):
        sigma_bad[i], flux_bad[i] = s, f
    spec_bad = Spectrum.from_arrays(WAVE, flux_bad, sigma_bad)
    spec_good = Spectrum.from_arrays(WAVE, flux, sigma)

    # the same window with a +-1 km/s hole at each bad pixel (pixels are ~5 km/s apart)
    edges = [-400.0] + [x for i in sorted(idx) for x in (v_pix[i] - 1.0, v_pix[i] + 1.0)] + [400.0]
    carved = LineWindowSet(windows=(LineWindow(
        tempname="HI_1215", z=0.0,
        velocity_ranges_kms=tuple(zip(edges[0::2], edges[1::2]))),))
    keep = np.asarray(WINDOWS.to_pixel_mask(WAVE), bool)
    keep[idx] = False
    assert np.array_equal(np.asarray(carved.to_pixel_mask(WAVE), bool), keep), \
        "carved windows must drop exactly the bad pixels"

    kw = dict(marginalize_continuum=marginal,
              continuum_prior=ContinuumPrior(sigma_frac=0.08) if marginal else None)
    prob_bad = build_problem(pipe, spec_bad, WINDOWS, **kw)
    prob_ref = build_problem(pipe, spec_good, carved, **kw)
    return pipe, spec_bad, spec_good, carved, idx, prob_bad, prob_ref


def _xs(prob, n=6, seed=3):
    rng = np.random.default_rng(seed)
    ys = prob.y_init[None, :] + 0.3 * rng.standard_normal((n, prob.n_params))
    return np.asarray(jax.vmap(prob.y_to_x_full)(jnp.asarray(ys)))


CASES = [("identity", False), ("identity", True), ("chunked", False), ("chunked", True)]


@pytest.mark.parametrize("lsf_kind,marginal", CASES)
def test_bad_sigma_pixels_contribute_nothing_jax(lsf_kind, marginal):
    pipe, spec_bad, _, carved, idx, prob_bad, prob_ref = _case(lsf_kind, marginal)
    assert prob_bad.param_names == prob_ref.param_names
    mask = likelihood_pixel_mask(spec_bad, WINDOWS)
    assert not mask[idx].any()
    assert mask.sum() == np.asarray(WINDOWS.to_pixel_mask(WAVE)).sum() - idx.size

    xs = _xs(prob_bad)
    ll_bad = np.asarray(jax.vmap(prob_bad.log_likelihood_from_x)(jnp.asarray(xs)))
    ll_ref = np.asarray(jax.vmap(prob_ref.log_likelihood_from_x)(jnp.asarray(xs)))
    assert np.all(np.isfinite(ll_bad))
    np.testing.assert_allclose(ll_bad, ll_ref, rtol=1e-12, atol=1e-9)
    # a NaN flux at an excluded pixel must not reach the gradient either
    g = jax.grad(prob_bad.log_likelihood_from_x)(jnp.asarray(xs[0]))
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("lsf_kind,marginal", CASES)
def test_bad_sigma_pixels_contribute_nothing_fastlike(lsf_kind, marginal):
    pytest.importorskip("emcee")
    from tahr.fastlike import NumpyLogPosterior
    from tahr.mcmc.backends import freeze_model_spec

    pipe, spec_bad, spec_good, carved, _, prob_bad, prob_ref = _case(lsf_kind, marginal)
    twin_bad = NumpyLogPosterior(freeze_model_spec(prob_bad, pipe, spec_bad, WINDOWS, verify=True))
    twin_ref = NumpyLogPosterior(freeze_model_spec(prob_ref, pipe, spec_good, carved, verify=True))

    xs = _xs(prob_bad)
    ll_bad = np.asarray(twin_bad.loglike_x(xs))
    assert np.all(np.isfinite(ll_bad))
    np.testing.assert_allclose(ll_bad, np.asarray(twin_ref.loglike_x(xs)), rtol=1e-12, atol=1e-9)
    # and the twin still matches the JAX side on the bad-pixel data (test_fastlike's bound:
    # wofz vs rewofz)
    ll_jx = np.asarray(jax.vmap(prob_bad.log_likelihood_from_x)(jnp.asarray(xs)))
    np.testing.assert_allclose(ll_bad, ll_jx, rtol=0, atol=0.5)


def test_lm_treats_bad_sigma_pixels_like_the_mcmc():
    """LM <-> MCMC: least_squares_fit already drops bad-sigma pixels (weight 0); the same
    carved-window reference must reproduce its fit. NaN flux is excluded from this case:
    the LM residual is weight * (model - flux), and 0 * NaN is NaN."""
    pipe, spec_bad, spec_good, carved, idx, _, _ = _case("identity", False)
    flux = np.asarray(spec_bad.flux).copy()
    flux[~np.isfinite(flux)] = 0.0
    spec_bad = Spectrum.from_arrays(WAVE, flux, np.asarray(spec_bad.sigma))
    r_bad = least_squares_fit(pipe, spec_bad, WINDOWS, max_steps=60)
    r_ref = least_squares_fit(pipe, spec_good, carved, max_steps=60)
    assert np.isclose(r_bad.final_loss, r_ref.final_loss, rtol=1e-10, atol=1e-10)
