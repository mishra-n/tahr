"""Parity + isolation tests for the fork-safe NumPy twin (tahr.fastlike).

The binding contracts:
1. Constants and transforms are BIT-compatible with the JAX side (no Voigt
   involved → 1e-12 agreement).
2. Log-posterior parity across model shapes: |Δ| ≤ 0.5 vs JAX, with the
   residual attributed to wofz-vs-rewofz (the JAX side's Faddeeva
   approximation), verified on identity + chunked LSF (both pad modes),
   thermal/turb_frac/per_ion_total broadening, ordering, and the marginalized
   continuum.
3. fastlike modules never reference jax/tahr internals (static source scan).
4. The pool backend equals the serial twin exactly and survives close().
5. Cross-backend emcee posteriors agree (quantiles within MC noise).
"""

from __future__ import annotations

import os
import re

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

emcee = pytest.importorskip("emcee")

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    ContinuumPrior,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_gaussian_lsf,
    build_voigt_absorber,
    piece_from_spectrum,
)
from tahr.bijectors import bounded_inv
from tahr.fastlike import NumpyLogPosterior, NumpyPoolBackend
from tahr.mcmc.backends import freeze_model_spec
from tahr.mcmc.problem import build_problem
from tahr.mcmc.ordering import ColumnOrder, VelocityOrder

_BOUNDS = {"N_HI": (1e12, 1e17), "N_OVI": (1e12, 1e16), "v": (-200.0, 200.0),
           "T": (1e3, 1e6), "b_other": (1.0, 80.0), "b_ref": (2.0, 60.0),
           "b_HI": (2.0, 60.0), "b_OVI": (2.0, 60.0)}


def _abs(kind, lines=("LyA",), logN=13.8, v=-10.0, freeze=()):
    if kind == "thermal":
        bs = {"kind": "thermal", "T_initial": 2e4, "b_other_initial": 11.0}
    elif kind == "turb_frac":
        bs = {"kind": "turb_frac", "b_ref_initial": 16.0, "f_turb_initial": 0.7}
    elif kind == "per_ion_total":
        bs = {"kind": "per_ion_total",
              "b_initial": {"HI": 17.0, "OVI": 24.0}}
    else:
        bs = {"kind": "frozen", "b_kms": 25.0}
    N_init = {"HI": 10.0 ** logN}
    if "OVI_1" in lines:
        N_init["OVI"] = 10.0 ** (logN - 0.6)
    return build_voigt_absorber(line_tempnames=list(lines), z=0.0,
                                broadening_spec=bs, N_initial=N_init,
                                v_initial=v, bounds=_BOUNDS, freeze=freeze)


def _spectrum_for(truth, wave, seed, noise=0.01):
    rng = np.random.default_rng(seed)
    lsf_is_id = isinstance(truth.lsf, IdentityLSF)
    clean = np.asarray(truth(jnp.asarray(wave)) if lsf_is_id
                       else truth._call_chunked(jnp.asarray(wave)))
    sigma = np.full_like(wave, noise)
    return Spectrum.from_arrays(wave, clean + rng.normal(0, sigma), sigma)


def _piece(wave, coefs):
    p = piece_from_spectrum(
        Spectrum.from_arrays(wave, np.ones_like(wave), np.full_like(wave, 0.01)),
        rest_wavelength_aa=1215.67, z=0.0,
        velocity_domain_kms=(-500.0, 500.0), n_interior_knots=3)
    raw = bounded_inv(jnp.asarray(np.asarray(coefs)), *[float(b) for b in p.coef_bounds])
    return eqx.tree_at(lambda q: q.knot_coef_raw, p, jnp.asarray(raw))


def _parity_case(name):
    """Build (problem, pipeline, spectrum, windows) for a named model shape."""
    wave = np.linspace(1208.0, 1223.0, 700)
    windows = LineWindowSet.uniform(tempnames=["LyA"], z=0.0, vmin=-400.0, vmax=400.0)

    if name == "identity_thermal_colorder":
        a0, a1 = _abs("thermal", v=-30.0), _abs("thermal", v=25.0, logN=14.1)
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=IdentityLSF())
        spec = _spectrum_for(pipe, wave, 1)
        prob = build_problem(pipe, spec, windows, ordering=[ColumnOrder("HI", [0, 1])])
    elif name in ("chunked_marg_constant", "chunked_marg_edge"):
        pad = "constant" if name.endswith("constant") else "edge"
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0, pad_mode=pad)
        a0, a1 = _abs("turb_frac", v=-30.0), _abs("turb_frac", v=25.0, logN=14.0)
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.04, 0.97, 1.03, 0.99, 1.02)),))
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 2)
        prob = build_problem(pipe, spec, windows, ordering=[VelocityOrder([0, 1])],
                             marginalize_continuum=True,
                             continuum_prior=ContinuumPrior(sigma_frac=0.08))
    elif name == "chunked_mixed_kinds":
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=10.0)
        a0 = _abs("per_ion_total", lines=("LyA", "OVI_1"), v=-20.0)
        a1 = _abs("frozen", v=40.0, logN=13.4, freeze=("v",))
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 3)
        prob = build_problem(pipe, spec, windows)
    elif name == "chunked_sampledcont":
        # non-marginalized continuum: sampled coefficients AND sampled locations
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.03, 0.98, 1.02, 1.0, 0.99)),))
        pipe = AbsorptionPipeline(absorbers=(_abs("turb_frac", v=-10.0),),
                                  continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 4)
        prob = build_problem(pipe, spec, windows)          # marginalize=False
    elif name == "identity_marg_locs":
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.02, 0.97, 1.04, 0.99, 1.01)),))
        pipe = AbsorptionPipeline(absorbers=(_abs("thermal", v=-5.0),),
                                  continuum=cont, lsf=IdentityLSF())
        spec = _spectrum_for(pipe, wave, 5)
        prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                             continuum_prior=ContinuumPrior(sigma_frac=0.08))
    else:
        raise ValueError(name)
    return prob, pipe, spec, windows


# the chunked_marg / identity_marg cases sample knot LOCATIONS by default
# (physical-axis ordered groups); chunked_sampledcont additionally samples the
# coefficients — together these cover every continuum mode of the twin.
CASES = ["identity_thermal_colorder", "chunked_marg_constant",
         "chunked_marg_edge", "chunked_mixed_kinds", "chunked_sampledcont",
         "identity_marg_locs"]


@pytest.mark.parametrize("case", CASES)
def test_logpost_parity(case):
    prob, pipe, spec, windows = _parity_case(case)
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    twin = NumpyLogPosterior(fspec)

    rng = np.random.default_rng(11)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((16, prob.n_params))
    lp_np = twin(ys)
    lp_jx = np.asarray(jax.vmap(prob.log_posterior_from_y)(jnp.asarray(ys)))
    assert np.all(np.isfinite(lp_np))
    # residual = wofz (exact) vs rewofz (series) — the JAX approximation error
    np.testing.assert_allclose(lp_np, lp_jx, rtol=0, atol=0.5)

    # transforms carry no Voigt error: x parity is essentially exact
    for y in ys[:4]:
        x_np, _ = twin._y_to_x_and_logjac(np.asarray(y))
        x_jx = np.asarray(prob.y_to_x_full(jnp.asarray(y)))
        np.testing.assert_allclose(x_np, x_jx, rtol=0, atol=1e-10)


def test_voigt_backends_agree():
    """numba Algorithm-916 (when available) vs exact wofz over the used domain.

    The ≤2e-6 relative bound is the asymptotic branch's designed accuracy —
    the JAX model shares that error exactly (same series, same |z|²=112 rule),
    so with the numba backend twin↔JAX parity actually TIGHTENS."""
    from tahr.fastlike.voigt import _voigt_numba, _voigt_wofz, voigt_backend

    assert voigt_backend() in ("numba", "wofz")
    if _voigt_numba is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(3)
    a = np.array([1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 2.0])
    u = np.concatenate([np.linspace(-40, 40, 1201), rng.uniform(9.5, 11.5, 300)])
    U = np.repeat(u[:, None], a.shape[0], axis=1)
    got = _voigt_numba(a, U)
    ref = _voigt_wofz(a, U)
    np.testing.assert_allclose(got, ref, rtol=2e-6, atol=1e-280)


def test_loglike_x_parity():
    """twin.loglike_x (the nested-sampler entry) vs the JAX log-likelihood —
    same tolerance/attribution as the log-posterior parity."""
    prob, pipe, spec, windows = _parity_case("chunked_marg_constant")
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    twin = NumpyLogPosterior(fspec)
    rng = np.random.default_rng(21)
    ys = prob.y_init[None, :] + 0.3 * rng.standard_normal((8, prob.n_params))
    xs = np.asarray(jax.vmap(prob.y_to_x_full)(jnp.asarray(ys)))
    ll_np = twin.loglike_x(xs)
    ll_jx = np.asarray(jax.vmap(prob.log_likelihood_from_x)(jnp.asarray(xs)))
    np.testing.assert_allclose(ll_np, ll_jx, rtol=0, atol=0.5)


def test_constants_match_tahr():
    from tahr import _constants as jc
    from tahr.fastlike import _constants as nc
    for name in ("C_KMS", "C_AS", "PREFACTOR_TAU_CM2_HZ", "THERMAL_B_COEF", "SQRT_PI"):
        assert getattr(jc, name) == getattr(nc, name)


def test_fastlike_sources_are_jax_free():
    pkg = os.path.join(os.path.dirname(__file__), "..", "fastlike")
    bad = re.compile(r"^\s*(import jax|from jax|import tahr\b|from tahr\b)")
    for fname in os.listdir(pkg):
        if not fname.endswith(".py"):
            continue
        with open(os.path.join(pkg, fname)) as fh:
            for lineno, line in enumerate(fh, 1):
                assert not bad.match(line), f"{fname}:{lineno}: {line.strip()!r}"


def test_pool_backend_matches_serial_exactly():
    prob, pipe, spec, windows = _parity_case("chunked_marg_constant")
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    twin = NumpyLogPosterior(fspec)
    rng = np.random.default_rng(5)
    ys = prob.y_init[None, :] + 0.3 * rng.standard_normal((10, prob.n_params))
    with NumpyPoolBackend(fspec, n_processes=4) as pool:
        assert pool.start_method in ("fork", "spawn")
        out = pool(ys)
    np.testing.assert_allclose(out, twin(ys), rtol=0, atol=0)


def test_cross_backend_posterior_agreement():
    """emcee with the JAX backend vs the fastlike pool: same posterior.

    The two backends differ only by wofz-vs-rewofz (~0.1 in log-posterior);
    chains decorrelate chaotically, so agreement is bounded by MC noise —
    at ESS ~2000 the quantile s.e. is ~0.03σ; threshold 0.08σ ≈ 3 s.e.
    """
    from tahr.mcmc.sampler import EmceeSampler

    prob, pipe, spec, windows = _parity_case("chunked_marg_constant")
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=True)

    n = prob.n_params
    kw = dict(n_walkers=24, n_steps=1500, burn=500, seed=7, moves="de",
              progress=False)
    out_j = EmceeSampler().run(prob, **kw)
    pool = NumpyPoolBackend(fspec, n_processes=4)
    out_p = EmceeSampler().run(prob, log_prob_backend=pool, **kw)

    xs_j = np.asarray(jax.vmap(prob.y_to_x_full)(
        jnp.asarray(out_j.chain_y.reshape(-1, n))))
    xs_p = np.asarray(jax.vmap(prob.y_to_x_full)(
        jnp.asarray(out_p.chain_y.reshape(-1, n))))
    for i, name in enumerate(prob.param_names):
        std = 0.5 * (xs_j[:, i].std() + xs_p[:, i].std())
        for q in (0.16, 0.5, 0.84):
            dq = abs(np.quantile(xs_j[:, i], q) - np.quantile(xs_p[:, i], q))
            assert dq <= 0.08 * std + 1e-12, (
                f"{name} q{q}: |Δ|={dq:.4g} > 0.08σ={0.08 * std:.4g}")
