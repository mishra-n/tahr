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
from tahr.atomic import CATALOG
from tahr.lsf import combine_instrument_lsfs
from tahr.fastlike import NumpyLogPosterior, NumpyPoolBackend
from tahr.mcmc.backends import freeze_model_spec
from tahr.mcmc.problem import build_problem
from tahr.mcmc.ordering import ColumnOrder, VelocityOrder

_BOUNDS = {"N_HI": (1e12, 1e17), "N_OVI": (1e12, 1e16), "v": (-200.0, 200.0),
           "T": (1e3, 1e6), "b_other": (1.0, 80.0), "b_ref": (2.0, 60.0),
           "b_HI": (2.0, 60.0), "b_OVI": (2.0, 60.0)}


def _abs(kind, lines=("HI_1215",), logN=13.8, v=-10.0, freeze=()):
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
    if "OVI_1031" in lines:
        N_init["OVI"] = 10.0 ** (logN - 0.6)
    return build_voigt_absorber(line_tempnames=list(lines), z=0.0,
                                broadening_spec=bs, N_initial=N_init,
                                v_initial=v, bounds=_BOUNDS, freeze=freeze)


def _abs_at(z, kind="turb_frac", lines=("HI_1215",), logN=13.6, v=0.0):
    """_abs but at an arbitrary redshift, for a line in a spliced trailing arm."""
    bs = ({"kind": "turb_frac", "b_ref_initial": 12.0, "f_turb_initial": 0.5}
          if kind == "turb_frac" else {"kind": "frozen", "b_kms": 12.0})
    return build_voigt_absorber(line_tempnames=list(lines), z=z, broadening_spec=bs,
                                N_initial={"HI": 10.0 ** logN}, v_initial=v,
                                bounds=_BOUNDS)


def _piece_at(wave, coefs, rest_aa, z, vdom=(-500.0, 500.0), n_knots=3):
    """_piece but for an arbitrary (rest_wavelength, z) — a continuum piece whose
    chunk_ids point at a trailing chunk rather than the first one."""
    p = piece_from_spectrum(
        Spectrum.from_arrays(wave, np.ones_like(wave), np.full_like(wave, 0.01)),
        rest_wavelength_aa=rest_aa, z=z,
        velocity_domain_kms=vdom, n_interior_knots=n_knots)
    raw = bounded_inv(jnp.asarray(np.asarray(coefs)), *[float(b) for b in p.coef_bounds])
    return eqx.tree_at(lambda q: q.knot_coef_raw, p, jnp.asarray(raw))


# A spliced grid whose REDDEST chunk starts within max_chunk_len of the end, so
# max(chunk_starts) + max_chunk_len > n_wave. max_chunk_len is a GLOBAL maximum over
# chunks, so a short trailing arm inherits a slice length set by the widest chunk
# somewhere else entirely — see _lsf_apply's docstring in tahr/fastlike/model.py.
# The two blocks must be separated in INDEX space: _merge_overlapping_chunks joins on
# pixel adjacency, and adjacent blocks collapse into one chunk (which is its own hazard).
_SPLICE_UV = np.linspace(1200.0, 1245.0, 900)
_SPLICE_TR = np.linspace(1600.0, 1602.0, 90)
_SPLICE_WAVE = np.concatenate([_SPLICE_UV, _SPLICE_TR])
_SPLICE_Z_TR = 1601.0 / 1215.6701 - 1.0


def _spliced_windows():
    w_uv = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-600.0, vmax=600.0)
    w_tr = LineWindowSet.uniform(tempnames=["HI_1215"], z=_SPLICE_Z_TR,
                                 vmin=-120.0, vmax=120.0)
    return w_uv, w_tr, LineWindowSet(windows=tuple(w_uv.windows) + tuple(w_tr.windows))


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
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400.0, vmax=400.0)

    if name == "identity_thermal_colorder":
        a0, a1 = _abs("thermal", v=-30.0), _abs("thermal", v=25.0, logN=14.1)
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=IdentityLSF())
        spec = _spectrum_for(pipe, wave, 1)
        prob = build_problem(pipe, spec, windows, ordering=[ColumnOrder("HI", [0, 1])])
    elif name == "chunked_derived_prior":
        # a (T, b_NT) prior applied while sampling (b_ref, f_turb): the twin must
        # mirror both the density AND the hard support, or the pool silently
        # samples a different posterior than the jax backend.
        from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0, pad_mode="constant")
        a0, a1 = _abs("turb_frac", v=-30.0), _abs("turb_frac", v=25.0, logN=14.0)
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 5)
        prob = build_problem(pipe, spec, windows, priors=PriorSpec(
            broadening=BroadeningPrior(T=ParamPrior(scale="log", bounds=(1e3, 5e5)),
                                       b_NT=ParamPrior(scale="linear", bounds=(0.0, 40.0)))))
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
    elif name in ("chunked_end_of_grid", "chunked_end_of_grid_edge"):
        # REGRESSION: the twin used to CLAMP the slice start to n_wave - max_chunk_len,
        # mirroring an older jax operator. tahr/lsf.py now pads by the overrun instead.
        # Clamping convolves the wrong pixels with this chunk's kernel, leaves the
        # chunk's real pixels unconvolved, and restores `orig` over a later region,
        # undoing an earlier chunk. It cost a joint COS+MIKE model 120 nats and silently
        # drifted an already-sampled posterior by tens of nats.
        pad = "edge" if name.endswith("edge") else "constant"
        wave = _SPLICE_WAVE
        w_uv, w_tr, windows = _spliced_windows()
        # two different kernel lengths, the wide chunk NOT last
        lsf = combine_instrument_lsfs(
            build_gaussian_lsf(wave, w_uv, fwhm_kms=30.0, pad_mode=pad),
            build_gaussian_lsf(wave, w_tr, fwhm_kms=6.0, pad_mode=pad))
        a0 = _abs("turb_frac", v=-20.0)
        a1 = _abs_at(_SPLICE_Z_TR, v=10.0, logN=13.5)
        # a continuum piece on EACH chunk: the trailing one is the path that carried the
        # whole error, because with marginalize_continuum the line profile lives in the
        # design matrix columns rather than in m0.
        cont = ContinuumMosaic(pieces=(
            _piece(wave, (1.03, 0.98, 1.02, 0.99, 1.01)),
            _piece_at(wave, (1.02, 0.99, 1.01, 0.98, 1.02),
                      1215.6701, _SPLICE_Z_TR, vdom=(-120.0, 120.0)),
        ))
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 11)
        prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                             continuum_prior=ContinuumPrior(sigma_frac=0.08))
    elif name == "chunked_mixed_kinds":
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=10.0)
        a0 = _abs("per_ion_total", lines=("HI_1215", "OVI_1031"), v=-20.0)
        a1 = _abs("frozen", v=40.0, logN=13.4, freeze=("v",))
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 3)
        prob = build_problem(pipe, spec, windows)
    elif name == "chunked_grouped_thermal":
        # grouped_T: one T per ion group (H I "low", O VI "high"), a shared b_other. The wave
        # grid covers BOTH Ly-alpha and O VI 1032 so both temperatures move the likelihood.
        wave = np.concatenate([np.linspace(1024.0, 1040.0, 600), np.linspace(1208.0, 1223.0, 700)])
        windows = LineWindowSet.uniform(tempnames=["HI_1215", "OVI_1031"], z=0.0, vmin=-400.0, vmax=400.0)
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
        grouped = build_voigt_absorber(
            line_tempnames=["HI_1215", "OVI_1031"], z=0.0,
            broadening_spec={"kind": "grouped_thermal", "groups": {"low": ["HI"], "high": ["OVI"]},
                             "T_initial": {"low": 2e4, "high": 3e5}, "b_other_initial": 9.0},
            N_initial={"HI": 10.0 ** 13.9, "OVI": 10.0 ** 13.6}, v_initial=-15.0,
            bounds={**_BOUNDS, "T_low": (1e3, 1e6), "T_high": (1e4, 1e7)})
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.03, 0.98, 1.02, 0.99, 1.01)),))
        pipe = AbsorptionPipeline(absorbers=(grouped, _abs("turb_frac", v=40.0, logN=13.3)),
                                  continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 7)
        prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                             continuum_prior=ContinuumPrior(sigma_frac=0.08))
    elif name == "chunked_sampledcont":
        # non-marginalized continuum: sampled coefficients AND sampled locations
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0)
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.03, 0.98, 1.02, 1.0, 0.99)),))
        pipe = AbsorptionPipeline(absorbers=(_abs("turb_frac", v=-10.0),),
                                  continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 4)
        prob = build_problem(pipe, spec, windows)          # marginalize=False
    elif name == "chunked_linear_N":
        # a non-detection sampled UNIFORM IN LINEAR N (in-fit upper limits, 2026-11-07) next to
        # a log-uniform detection, with a marginalized continuum whose knot locations are sampled
        # (the cfk error model): the twin must add the same +ln10*x term as the jax side.
        from tahr.mcmc.priors import ParamPrior, PriorSpec
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0, pad_mode="constant")
        a0, a1 = _abs("turb_frac", v=-30.0), _abs("turb_frac", v=60.0, logN=12.6)
        cont = ContinuumMosaic(pieces=(_piece(wave, (1.02, 0.99, 1.01, 0.98, 1.02)),))
        pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=cont, lsf=lsf)
        spec = _spectrum_for(pipe, wave, 13)
        prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                             continuum_prior=ContinuumPrior(sigma_frac=0.10),
                             priors=PriorSpec(by_name={"absorber_1_N_HI": ParamPrior(scale="linear")}))
        assert prob.prior_spec["absorber_1_N_HI"].startswith("Uniform"), prob.prior_spec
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
         "identity_marg_locs", "chunked_derived_prior",
         "chunked_end_of_grid", "chunked_end_of_grid_edge", "chunked_grouped_thermal",
         "chunked_linear_N"]


@pytest.mark.parametrize("case", ["chunked_end_of_grid", "chunked_end_of_grid_edge"])
def test_lsf_operator_parity_at_end_of_grid(case):
    """The twin's LSF must equal the jax LSF pixel-for-pixel when a chunk overruns.

    Asserted at the OPERATOR level, not through the log-posterior, so a failure points
    at tahr/fastlike/model.py::_lsf_apply rather than at "some number moved". The
    structural twin of test_lsf.py::test_chunk_at_end_of_grid_is_convolved, which guards
    the jax side; the twin had no matching test, which is how the two desynchronized.
    """
    prob, pipe, spec, windows = _parity_case(case)
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    twin = NumpyLogPosterior(fspec)

    n, L = int(fspec.n_wave), int(fspec.max_chunk_len)
    assert max(int(x) for x in fspec.chunk_starts) + L > n, (
        "not the pathological case: no chunk overruns the end of the grid, so this "
        "test would pass even with the clamp restored")
    # The frozen spec pads every kernel to one klen_max, so the per-chunk lengths live
    # on the pipeline's LSF. Two different lengths is what a spliced two-instrument grid
    # looks like, and no other parity case exercises it.
    assert len({int(k) for k in pipe.lsf.kernel_lengths}) > 1, (
        "expected two different kernel lengths")

    rng = np.random.default_rng(0)
    flux = 1.0 + 0.05 * rng.standard_normal(n)
    got = twin._lsf_apply(flux)
    want = np.asarray(pipe.lsf(jnp.asarray(flux)))
    assert got.shape == want.shape
    assert np.allclose(got, want, atol=1e-12), (
        f"twin/jax LSF disagree by {np.max(np.abs(got - want)):.3e} over "
        f"{int(np.sum(~np.isclose(got, want, atol=1e-12)))} pixels")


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


def test_derived_prior_dead_region_parity():
    """Out of a (T, b_NT) prior's support BOTH backends must return exactly -inf.

    The twin short-circuits the Voigt there and the JAX side uses
    jnp.where(isfinite(dp), ...); an approximate match is not good enough,
    because -inf vs a large finite number is the difference between a rejected
    proposal and a corrupted chain.
    """
    prob, pipe, spec, windows = _parity_case("chunked_derived_prior")
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    twin = NumpyLogPosterior(fspec)
    assert fspec.derived_broadening, "the twin did not receive the prior at all"

    t = prob.derived_broadening[0]
    ys = np.repeat(prob.y_init[None, :], 3, axis=0)
    ys[0, t.i_f_turb] = 12.0      # f_turb -> 1, so b_NT blows past its ceiling
    ys[1, t.i_b_ref] = 12.0       # b_ref -> its max, so T blows past its ceiling
    ys[2, t.i_b_ref] = -12.0      # b_ref -> its min, so T falls below its floor
    lp_np = np.atleast_1d(twin(ys))
    lp_jx = np.asarray(jax.vmap(prob.log_posterior_from_y)(jnp.asarray(ys)))
    assert np.all(np.isneginf(lp_np)), lp_np
    assert np.all(np.isneginf(lp_jx)), lp_jx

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


@pytest.mark.parametrize("case", ["chunked_marg_constant", "chunked_grouped_thermal"])
def test_pool_backend_matches_serial_exactly(case):
    prob, pipe, spec, windows = _parity_case(case)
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


# ---------------------------------------------------------------------------
# Restricted-support design-matrix columns (marginalized continuum, chunked LSF)
#
# NumpyLogPosterior builds each marginal column from its own piece's eval rows,
# convolved only within the kernel's reach (_build_column_plan), instead of the
# whole max_chunk_len slice of every chunk the piece touches on two full-grid
# temporaries (_marginal_columns_full, the original code, kept as the reference).
# The geometry below is the one that made the reference path slow on the DLA fits,
# shrunk: ONE wide chunk sets the global max_chunk_len, so every narrow metal chunk's
# slice runs far past its own end (over other chunks), and the reddest one overruns
# the grid. Two kernel widths, per-window pieces, no piece on Ly-alpha. The CGM case
# is the other family we fit: a COS metal-line system (two components + a foreground
# interloper, G130M/G160M kernels, many short windows grouped into several chunks).
# ---------------------------------------------------------------------------
_DLA_WAVE = np.linspace(1185.0, 1265.0, 3201)
_DLA_METALS = ("SiII_1190", "SiII_1193", "NV_1238", "NV_1242", "SiII_1260")
_DLA_BOUNDS = {**_BOUNDS, "N_SiII": (1e11, 1e16), "N_SiIII": (1e11, 1e15),
               "N_NV": (1e11, 1e15), "N_CIII": (1e11, 1e15), "N_NIII": (1e11, 1e15),
               "N_CII": (1e11, 1e16)}


def _dla_like_case(n_knots, pad, edge_piece=False):
    """(problem, pipeline, spectrum, windows) for the DLA-like chunk geometry.

    ``n_knots`` interior knots per piece (0 = level + tilt, the DLA fits' setting;
    >0 = sampled knot LOCATIONS). ``edge_piece`` widens the Si II 1260 piece past its
    chunk's last pixel, so the "edge" pad fill reads a piece row (the fill term)."""
    wave = _DLA_WAVE
    w_lya = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-900.0, vmax=900.0)
    w_met = LineWindowSet.uniform(tempnames=list(_DLA_METALS), z=0.0,
                                  vmin=-300.0, vmax=300.0)
    windows = LineWindowSet(windows=tuple(w_lya.windows) + tuple(w_met.windows))
    lsf = combine_instrument_lsfs(
        build_gaussian_lsf(wave, w_lya, fwhm_kms=60.0, grouping_delta_aa=4.0,
                           pad_mode=pad),
        build_gaussian_lsf(wave, w_met, fwhm_kms=15.0, grouping_delta_aa=1.0,
                           pad_mode=pad))
    hi = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 20.0, "f_turb_initial": 0.6},
        N_initial={"HI": 10.0 ** 14.3}, v_initial=-15.0, bounds=_DLA_BOUNDS)
    met = build_voigt_absorber(
        line_tempnames=list(_DLA_METALS), z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 14.0, "f_turb_initial": 0.6},
        N_initial={"SiII": 10.0 ** 13.4, "NV": 10.0 ** 13.3},
        v_initial=10.0, bounds=_DLA_BOUNDS)
    rng = np.random.default_rng(31 + n_knots)
    pieces = []
    for tn in _DLA_METALS:
        lam0 = float(CATALOG.lookup(tn).lam0_aa)
        vdom = (-300.0, 1500.0) if (edge_piece and tn == "SiII_1260") else (-300.0, 300.0)
        coefs = tuple(1.0 + 0.03 * rng.standard_normal(n_knots + 2))
        pieces.append(_piece_at(wave, coefs, lam0, 0.0, vdom=vdom, n_knots=n_knots))
    cont = ContinuumMosaic(pieces=tuple(pieces))
    pipe = AbsorptionPipeline(absorbers=(hi, met), continuum=cont, lsf=lsf)
    spec = _spectrum_for(pipe, wave, 41 + n_knots)
    prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    return prob, pipe, spec, windows


_CGM_Z = 0.35
_CGM_WAVE = np.linspace(1300.0, 1410.0, 4401)
# one continuum piece per window except C II 1036, whose window overlaps O VI 1037's
_CGM_PIECES = ("HI_1025", "HI_972", "CIII_977", "NIII_989", "OVI_1031", "OVI_1037")


def _cgm_case(n_knots, pad, edge_piece=False):
    """(problem, pipeline, spectrum, windows) for a COS-like CGM metal-line system.

    Two components (low ions + H I at -35 km/s; H I + C III + O VI at +40 km/s), an
    H I Ly-alpha interloper at z = 0.1401 inside the Ly-beta window, G130M-like and
    G160M-like Gaussian kernels split at 1350 A. ``edge_piece`` stretches the N III
    piece past its chunk's last pixel (edge-fill term)."""
    wave = _CGM_WAVE
    tn_h = ["HI_1025", "HI_972"]
    tn_m = ["CIII_977", "NIII_989", "OVI_1031", "OVI_1037", "CII_1036"]
    w_h = LineWindowSet.uniform(tempnames=tn_h, z=_CGM_Z, vmin=-400.0, vmax=400.0)
    w_m = LineWindowSet.uniform(tempnames=tn_m, z=_CGM_Z, vmin=-300.0, vmax=300.0)
    windows = LineWindowSet(windows=tuple(w_h.windows) + tuple(w_m.windows))
    obs = {t: CATALOG.lookup(t).lam0_aa * (1 + _CGM_Z) for t in tn_h + tn_m}
    blue = [t for t in tn_h + tn_m if obs[t] < 1350.0]
    red = [t for t in tn_h + tn_m if obs[t] >= 1350.0]
    sub = lambda ts: LineWindowSet(windows=tuple(w for w in windows.windows
                                                 if w.tempname in ts))
    lsf = combine_instrument_lsfs(
        build_gaussian_lsf(wave, sub(blue), fwhm_kms=16.0, grouping_delta_aa=2.0,
                           pad_mode=pad),
        build_gaussian_lsf(wave, sub(red), fwhm_kms=20.0, grouping_delta_aa=2.0,
                           pad_mode=pad))
    tf = lambda b: {"kind": "turb_frac", "b_ref_initial": b, "f_turb_initial": 0.5}
    c0 = build_voigt_absorber(
        line_tempnames=["HI_1025", "HI_972", "CIII_977", "NIII_989", "CII_1036"], z=_CGM_Z,
        broadening_spec=tf(18.0), v_initial=-35.0, bounds=_DLA_BOUNDS,
        N_initial={"HI": 10.0 ** 15.2, "CIII": 10.0 ** 13.3, "NIII": 10.0 ** 13.4,
                   "CII": 10.0 ** 13.5})
    c1 = build_voigt_absorber(
        line_tempnames=["HI_1025", "HI_972", "CIII_977", "OVI_1031", "OVI_1037"], z=_CGM_Z,
        broadening_spec=tf(30.0), v_initial=40.0, bounds=_DLA_BOUNDS,
        N_initial={"HI": 10.0 ** 14.3, "CIII": 10.0 ** 12.8, "OVI": 10.0 ** 14.0})
    fg = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.1401, broadening_spec=tf(25.0), v_initial=0.0,
        N_initial={"HI": 10.0 ** 13.6}, bounds=_DLA_BOUNDS)
    rng = np.random.default_rng(61 + n_knots)
    pieces = []
    for tn in _CGM_PIECES:
        vdom = (-300.0, 1500.0) if (edge_piece and tn == "NIII_989") else (-300.0, 300.0)
        coefs = tuple(1.0 + 0.03 * rng.standard_normal(n_knots + 2))
        pieces.append(_piece_at(wave, coefs, float(CATALOG.lookup(tn).lam0_aa), _CGM_Z,
                                vdom=vdom, n_knots=n_knots))
    pipe = AbsorptionPipeline(absorbers=(c0, c1, fg),
                              continuum=ContinuumMosaic(pieces=tuple(pieces)), lsf=lsf)
    spec = _spectrum_for(pipe, wave, 71 + n_knots)
    prob = build_problem(pipe, spec, windows, ordering=[VelocityOrder([0, 1])],
                         marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    return prob, pipe, spec, windows


_RESTRICTED_CASES = {
    "cgm_knots0_constant": lambda: _cgm_case(0, "constant"),
    "cgm_knots0_edge": lambda: _cgm_case(0, "edge", edge_piece=True),
    "cgm_knots2_constant": lambda: _cgm_case(2, "constant"),
    "cgm_knots2_edge": lambda: _cgm_case(2, "edge", edge_piece=True),
    "dla_knots0_constant": lambda: _dla_like_case(0, "constant"),
    "dla_knots0_edge": lambda: _dla_like_case(0, "edge", edge_piece=True),
    "dla_knots3_constant": lambda: _dla_like_case(3, "constant"),
    "dla_knots3_edge": lambda: _dla_like_case(3, "edge", edge_piece=True),
    **{c: (lambda c=c: _parity_case(c)) for c in (
        "chunked_marg_constant", "chunked_marg_edge", "chunked_end_of_grid",
        "chunked_end_of_grid_edge", "chunked_grouped_thermal")},
}


def _expand_rows(twin, M_compact):
    """The plan's compact design matrix on every likelihood row (zeros elsewhere)."""
    full = np.zeros((twin.s.sel_full.shape[0], M_compact.shape[1]))
    full[twin._col_plan.rows] = M_compact
    return full


def _jax_columns(pipe, fspec, e, B):
    """M_k = LSF(S0(e ⊙ B_k)) − LSF(0) at the likelihood pixels, computed by the JAX
    operator exactly as linear_marginal.model_affine_parts does (input scattered at
    LSF-chunk pixels only), from the twin's own e and B so no Voigt error enters."""
    n = fspec.n_wave
    chunk_px = np.zeros(n, bool)
    chunk_px[np.asarray(pipe.lsf.chunk_indices_flat)] = True
    base = np.asarray(pipe.lsf(jnp.zeros(n)))
    cols = []
    for k in range(B.shape[1]):
        z = np.zeros(n)
        z[fspec.eval_idx] = e * B[:, k]
        z[~chunk_px] = 0.0
        cols.append((np.asarray(pipe.lsf(jnp.asarray(z))) - base)[fspec.sel_full])
    return np.stack(cols, axis=1)


@pytest.mark.parametrize("case", list(_RESTRICTED_CASES))
def test_restricted_columns_match_full_grid_reference(case):
    """Old (full-grid) vs new (restricted-support) marginal columns and log-likelihood.

    The new path must reproduce the reference to rounding, at random points that move
    absorbers AND sampled knot locations: the design matrix to 1e-13 (entries are O(1)),
    the log-likelihood to 1e-10 + 1e-14 * quad0. quad0 = Σ r0² W is the size of the two
    terms the marginal likelihood is the difference of (m0 is zero inside every piece
    domain, so r0 there is the data itself: quad0 ~ 1e6-1e7 on these cases while the
    log-likelihood is ~1e3), so ~eps * quad0 is the floor that ANY reordering of the same
    sums reaches; measured |Δ| / quad0 ~ 1e-16."""
    prob, pipe, spec, windows = _RESTRICTED_CASES[case]()
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    new = NumpyLogPosterior(fspec)
    old = NumpyLogPosterior(fspec, restrict_columns=False)
    assert new._col_plan is not None, "restricted plan declined a standard chunk layout"
    assert old._col_plan is None
    # the freeze-time self-check ran, passed, and left the plan on
    assert fspec.meta["column_plan_check"] <= 1e-12
    assert fspec.meta.get("restrict_columns", True)

    if case.startswith(("dla_", "cgm_")):
        # the geometry is the point of these cases -- prove it is what it claims
        starts, L, n = fspec.chunk_starts, fspec.max_chunk_len, fspec.n_wave
        lens = fspec.chunk_stops - starts
        n_pieces = len(_DLA_METALS if case.startswith("dla_") else _CGM_PIECES)
        assert len(starts) >= 4, "need several chunks"
        assert len({int(k) for k in pipe.lsf.kernel_lengths}) > 1
        assert len(fspec.continuum.pieces) == n_pieces
        assert sum(len(p[2]) for p in new._col_plan.pieces) >= n_pieces
        if case.startswith("dla_"):
            assert lens.min() < L // 2, "need a wide chunk + narrow ones"
            assert int(starts.max()) + L > n, "need a chunk overrunning the grid end"
        n_knots = int(case.split("knots")[1][0])
        assert all(sum(k == "x" for k, _ in p.loc_src) == n_knots
                   for p in fspec.continuum.pieces), "interior knot locations not sampled"
        if case.endswith("edge"):
            assert any(blk.fill_pos is not None
                       for p in new._col_plan.pieces for blk in p[2]), (
                "no piece reaches its chunk's last pixel: the edge-fill term is untested")

    rng = np.random.default_rng(13)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((12, prob.n_params))
    for y in ys:
        x, _ = new._y_to_x_and_logjac(y)
        e = new._absorption(x)
        M_old = old._marginal_columns_full(e, x)
        M_new = _expand_rows(new, new._marginal_columns_restricted(e, x))
        np.testing.assert_allclose(M_new, M_old, rtol=0, atol=1e-13)
        full = np.ones(fspec.n_wave)
        full[fspec.eval_idx] = e * fspec.continuum.c0_eval
        r0 = fspec.flux_sel - new._lsf_apply(full)[fspec.sel_full]
        tol = 1e-10 + 1e-14 * float(np.sum(r0 * r0 * fspec.inv_var_sel))
        ll_new, ll_old = new.loglike_from_x(x), old.loglike_from_x(x)
        assert np.isfinite(ll_new)
        assert abs(ll_new - ll_old) <= tol, (ll_new, ll_old, ll_new - ll_old, tol)
        assert abs(new(y) - old(y)) <= tol


@pytest.mark.parametrize("case", ["dla_knots0_constant", "dla_knots3_edge",
                                  "cgm_knots0_constant", "cgm_knots2_edge",
                                  "chunked_end_of_grid_edge"])
def test_restricted_columns_match_jax_operator(case):
    """The restricted columns equal the JAX operator's LSF(S0(e ⊙ B_k)) − LSF(0)
    pixel-for-pixel (1e-12), on the twin's own e and B -- a Voigt-free check that the
    per-chunk reduction is the chunked LSF, overrun and edge fill included."""
    prob, pipe, spec, windows = _RESTRICTED_CASES[case]()
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    twin = NumpyLogPosterior(fspec)
    rng = np.random.default_rng(17)
    for y in prob.y_init[None, :] + 0.4 * rng.standard_normal((3, prob.n_params)):
        x, _ = twin._y_to_x_and_logjac(y)
        e = twin._absorption(x)
        _, B, _ = twin._continuum_parts(x)
        M_new = _expand_rows(twin, twin._marginal_columns_restricted(e, x))
        np.testing.assert_allclose(M_new, _jax_columns(pipe, fspec, e, B),
                                   rtol=0, atol=1e-12)


def _piece_free_chunk_tail_case(pad="constant"):
    """A piece-free SHORT chunk whose last pixels are likelihood pixels, inside the
    max_chunk_len slice of a chunk that carries a piece (L set by a third, wide chunk).

    In "constant" mode LSF(0) is nonzero over the short chunk's last kernel half-width
    (the 1.0 over-read fill). The full-grid reference copies its piece chunk's whole
    slice from a SUBSET convolution in which the short chunk was never convolved, so
    there it returns 0 − LSF(0) instead of the true 0. The JAX operator, and the
    restricted plan, give 0."""
    wave = np.linspace(1185.0, 1250.0, 2601)
    w_a = LineWindowSet.uniform(tempnames=["SiII_1193"], z=0.0, vmin=-250.0, vmax=250.0)
    w_b = LineWindowSet.uniform(tempnames=["SiIII_1206"], z=0.0, vmin=-300.0, vmax=300.0)
    w_c = LineWindowSet.uniform(tempnames=["NV_1238"], z=0.0, vmin=-300.0, vmax=300.0)
    windows = LineWindowSet(windows=tuple(w_a.windows) + tuple(w_b.windows)
                            + tuple(w_c.windows))
    lsf = combine_instrument_lsfs(
        build_gaussian_lsf(wave, w_a, fwhm_kms=20.0, grouping_delta_aa=1.0, pad_mode=pad),
        # chunk = line +- 0.5 A, narrower than its +-1.2 A window
        build_gaussian_lsf(wave, w_b, fwhm_kms=20.0, grouping_delta_aa=0.25, pad_mode=pad),
        build_gaussian_lsf(wave, w_c, fwhm_kms=20.0, grouping_delta_aa=6.0, pad_mode=pad))
    met = build_voigt_absorber(
        line_tempnames=["SiII_1193", "SiIII_1206", "NV_1238"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 14.0, "f_turb_initial": 0.6},
        N_initial={"SiII": 10.0 ** 13.3, "SiIII": 10.0 ** 12.8, "NV": 10.0 ** 13.2},
        v_initial=5.0, bounds=_DLA_BOUNDS)
    cont = ContinuumMosaic(pieces=(_piece_at(wave, (1.02, 0.98), 1193.2897, 0.0,
                                             vdom=(-250.0, 250.0), n_knots=0),))
    pipe = AbsorptionPipeline(absorbers=(met,), continuum=cont, lsf=lsf)
    spec = _spectrum_for(pipe, wave, 53)
    prob = build_problem(pipe, spec, windows, marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    return prob, pipe, spec, windows


def test_restricted_columns_piece_free_chunk_tail():
    """Where the reference's subset convolution is wrong, the plan follows JAX."""
    prob, pipe, spec, windows = _piece_free_chunk_tail_case()
    fspec = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    starts, stops, L = fspec.chunk_starts, fspec.chunk_stops, fspec.max_chunk_len
    assert len(starts) == 3
    # the short chunk's tail is inside the piece chunk's slice and holds likelihood px
    k2 = fspec.kernels.shape[1] // 2
    tail = np.arange(stops[1] - k2, stops[1])
    assert starts[0] + L > stops[1] and np.isin(tail, fspec.sel_full).any()
    assert np.max(np.abs(fspec.continuum.lsf_base_full[tail])) > 1e-3

    new = NumpyLogPosterior(fspec)
    old = NumpyLogPosterior(fspec, restrict_columns=False)
    x, _ = new._y_to_x_and_logjac(np.asarray(prob.y_init))
    e = new._absorption(x)
    _, B, _ = new._continuum_parts(x)
    M_jax = _jax_columns(pipe, fspec, e, B)
    M_new = _expand_rows(new, new._marginal_columns_restricted(e, x))
    np.testing.assert_allclose(M_new, M_jax, rtol=0, atol=1e-12)
    # the reference deviates exactly there (documented, not a contract)
    M_old = old._marginal_columns_full(e, x)
    bad = np.flatnonzero(np.any(np.abs(M_old - M_jax) > 1e-12, axis=1))
    assert np.all(np.isin(fspec.sel_full[bad], tail))


def test_freeze_time_column_plan_check_falls_back(monkeypatch):
    """A plan that disagrees with the full-grid LSF is caught ONCE at freeze time: the
    spec is pinned to the full-grid column path for every twin built from it (pool
    workers included), with a warning, and the build-time verify then checks that path."""
    import tahr.fastlike.model as fm

    build = fm.NumpyLogPosterior._build_column_plan

    def broken(self):
        plan = build(self)
        if plan is not None:                      # one wrong kernel tap in one block
            blk = next(b for p in plan.pieces for b in p[2])
            k = blk.kernel.copy()
            k[len(k) // 2] += 1e-3
            blk.kernel = k
        return plan

    prob, pipe, spec, windows = _RESTRICTED_CASES["cgm_knots0_constant"]()
    monkeypatch.setattr(fm.NumpyLogPosterior, "_build_column_plan", broken)
    with pytest.warns(RuntimeWarning, match="falling back to the full-grid column path"):
        fspec = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert fspec.meta["column_plan_check"] > 1e-6
    assert fspec.meta["restrict_columns"] is False
    twin = NumpyLogPosterior(fspec)
    assert twin._col_plan is None                 # default follows the spec
    assert NumpyLogPosterior(fspec, restrict_columns=True)._col_plan is not None
    monkeypatch.undo()
    ref = NumpyLogPosterior(fspec, restrict_columns=True)     # the unbroken plan
    ys = prob.y_init[None, :] + 0.3 * np.random.default_rng(3).standard_normal(
        (4, prob.n_params))
    np.testing.assert_allclose(twin(ys), ref(ys), rtol=0, atol=1e-8)
    with NumpyPoolBackend(fspec, n_processes=2) as pool:
        np.testing.assert_allclose(pool(ys), twin(ys), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Eval-pixel set = union of each likelihood pixel's kernel reach
#
# freeze_model_spec evaluates tau / continuum only at the chunk pixels an LSF output at
# a likelihood pixel reads through a NONZERO kernel tap (+ each chunk's last pixel in
# "edge" mode). The previous rule ("hull", kept for these tests) kept one hull per
# chunk across every masked gap and a chunk's whole max_chunk_len window when its slice
# overran the grid. Every other input pixel meets a zero tap, so the model at the
# likelihood pixels -- hence the log-posterior -- must not move.
# ---------------------------------------------------------------------------
def _ll_tol(spec):
    """1e-10 + 1e-14 * quad0 with quad0 bounded by sum((|flux| + 1)^2 W): the floor ANY
    reordering of the marginal sums reaches (test_restricted_columns_match_full_grid_
    reference explains why the floor scales with quad0, not with the log-likelihood)."""
    return 1e-10 + 1e-14 * float(np.sum((np.abs(spec.flux_sel) + 1.0) ** 2
                                        * spec.inv_var_sel))


@pytest.mark.parametrize("case", list(_RESTRICTED_CASES))
def test_eval_set_reach_drops_only_unread_pixels(case):
    """Scrambling the LSF input at every pixel the reduced eval set drops leaves the LSF
    output at the likelihood pixels BITWISE unchanged (zero taps add exact zeros), and the
    reduced set is a subset of the old hull inside the chunks."""
    prob, pipe, spec, windows = _RESTRICTED_CASES[case]()
    fh = freeze_model_spec(prob, pipe, spec, windows, verify=False, eval_set="hull")
    fr = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    assert np.all(np.isin(fr.eval_idx, fh.eval_idx))
    in_chunk = np.zeros(fr.n_wave, bool)
    for st, sp in zip(fr.chunk_starts, fr.chunk_stops):
        in_chunk[st:sp] = True
    assert np.all(in_chunk[fr.eval_idx]), "eval pixel outside every chunk"
    if case.startswith(("dla_", "cgm_")) or "end_of_grid" in case:
        assert fr.eval_idx.size < fh.eval_idx.size

    twin = NumpyLogPosterior(fr)
    dropped = np.ones(fr.n_wave, bool)
    dropped[fr.eval_idx] = False
    # a likelihood pixel in no chunk is pass-through: it reads itself (1.0 on both sides)
    dropped[fr.sel_full[~in_chunk[fr.sel_full]]] = False
    rng = np.random.default_rng(5)
    for _ in range(3):
        base = rng.uniform(0.0, 1.5, fr.n_wave)
        pert = base.copy()
        pert[dropped] = rng.uniform(-5.0, 5.0, int(dropped.sum()))
        np.testing.assert_array_equal(twin._lsf_apply(pert)[fr.sel_full],
                                      twin._lsf_apply(base)[fr.sel_full])


@pytest.mark.parametrize("case", list(_RESTRICTED_CASES) + [
    "chunked_mixed_kinds", "chunked_sampledcont", "chunked_derived_prior"])
def test_eval_set_reach_matches_hull_logpost(case):
    """Old (hull) vs new (reach) eval set: the same log-posterior at random points that
    move absorbers and sampled knot locations (measured bit-identical on every case;
    asserted to the rounding floor, since the marginal design matrix loses all-zero rows
    and BLAS may regroup the sums)."""
    mk = _RESTRICTED_CASES.get(case) or (lambda: _parity_case(case))
    prob, pipe, spec, windows = mk()
    fh = freeze_model_spec(prob, pipe, spec, windows, verify=False, eval_set="hull")
    fr = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    old, new = NumpyLogPosterior(fh), NumpyLogPosterior(fr)
    rng = np.random.default_rng(13)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((12, prob.n_params))
    lp_old, lp_new = old(ys), new(ys)
    assert np.all(np.isfinite(lp_new))
    np.testing.assert_allclose(lp_new, lp_old, rtol=0, atol=_ll_tol(fr))


# ---------------------------------------------------------------------------
# Fused optical depth (tahr.fastlike.voigt.tau_fused)
#
# One numba call per evaluation for every line of every absorber: the asymptotic branch
# in real arithmetic, branch-free, and the inner series only on the bisected range where
# |z|^2 < 112. Contract: exp(-tau) within rounding (<= 1e-14) of the per-absorber
# reference path, per-line parameters BITWISE equal to it, bisection == full scan
# bitwise, and the log-posterior within the marginal rounding floor.
# ---------------------------------------------------------------------------
def _needs_fused():
    from tahr.fastlike.voigt import fused_tau_available
    if not fused_tau_available():
        pytest.skip("fused tau kernel unavailable (no numba or TAHR_FASTLIKE_VOIGT=wofz)")


def _reference_line_params(twin, x):
    """Per-line (opz, sigma_D, a, coef) exactly as _absorption_reference builds them."""
    from tahr.fastlike._constants import C_AS, C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI
    opz, sD, a, coef = [], [], [], []
    for ab in twin.s.absorbers:
        v = twin._param(ab.v_src, x)
        N_ion = np.array([twin._param(sc, x) for sc in ab.N_src])
        sig = twin._b_per_line(ab, x) * (C_AS / ab.lam0_aa) / C_KMS
        opz.append((1.0 + ab.z) * (1.0 + v / C_KMS))
        sD.append(sig)
        a.append(ab.gamma_hz / (4.0 * np.pi * sig))
        coef.append(N_ion[ab.ion_idx] * PREFACTOR_TAU_CM2_HZ * ab.fosc / (SQRT_PI * sig))
    return (np.asarray(opz), np.concatenate(sD), np.concatenate(a), np.concatenate(coef))


@pytest.mark.parametrize("case", list(_RESTRICTED_CASES) + [
    "chunked_mixed_kinds", "chunked_sampledcont", "identity_thermal_colorder",
    "identity_marg_locs"])
def test_fused_tau_matches_reference(case):
    _needs_fused()
    from tahr.fastlike.voigt import tau_fused
    mk = _RESTRICTED_CASES.get(case) or (lambda: _parity_case(case))
    prob, pipe, spec, windows = mk()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert fs.meta["fused_tau_check"] <= 1e-14
    assert fs.meta.get("fused_tau", True)
    new, ref = NumpyLogPosterior(fs), NumpyLogPosterior(fs, fused_tau=False)
    assert new._tau_plan is not None and ref._tau_plan is None
    assert new._wave_monotone
    rng = np.random.default_rng(13)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((12, prob.n_params))
    p = new._tau_plan
    for y in ys:
        x, _ = new._y_to_x_and_logjac(y)
        for got, want in zip(p.resolve(x), _reference_line_params(ref, x)):
            np.testing.assert_array_equal(got, want)
        e = new._absorption(x)
        np.testing.assert_allclose(e, ref._absorption(x), rtol=0, atol=1e-14)
        opz, sD, a, coef = p.resolve(x)
        scan = tau_fused(fs.wave_eval, p.ptr, opz, p.nu0, sD, a, coef, False)
        np.testing.assert_array_equal(e, scan)          # bisection == full scan
    np.testing.assert_allclose(new(ys), ref(ys), rtol=0, atol=_ll_tol(fs))


def _offset_case():
    """chunked_marg_constant + a fitted wave offset whose range ENDS inside the Ly-alpha
    window: at dv > 0 the shifted pixels overtake the unshifted ones, so the optical-depth
    wavelengths are not monotone and the fused kernel must take its full-scan path."""
    from tahr import build_wave_offset
    wave = np.linspace(1208.0, 1223.0, 700)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400.0, vmax=400.0)
    lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0, pad_mode="constant")
    a0, a1 = _abs("turb_frac", v=-30.0), _abs("turb_frac", v=25.0, logN=14.0)
    cont = ContinuumMosaic(pieces=(_piece(wave, (1.04, 0.97, 1.03, 0.99, 1.02)),))
    off = build_wave_offset("blue_dv", 1200.0, 1215.67, dv_init=20.0)
    pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=cont, lsf=lsf,
                              wave_offsets=(off,))
    spec = _spectrum_for(pipe, wave, 2)
    prob = build_problem(pipe, spec, windows, ordering=[VelocityOrder([0, 1])],
                         marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    return prob, pipe, spec, windows


def test_fused_tau_non_monotone_offsets_full_scan():
    _needs_fused()
    prob, pipe, spec, windows = _offset_case()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    new, ref = NumpyLogPosterior(fs), NumpyLogPosterior(fs, fused_tau=False)
    i_dv = list(prob.param_names).index("blue_dv")
    rng = np.random.default_rng(3)
    n_nonmono = 0
    for y in prob.y_init[None, :] + 0.3 * rng.standard_normal((10, prob.n_params)):
        x, _ = new._y_to_x_and_logjac(y)
        w = new._wave_tau(x)
        n_nonmono += int(np.any(w[1:] < w[:-1]))
        np.testing.assert_allclose(new._absorption(x), ref._absorption(x), rtol=0,
                                   atol=1e-14)
        assert abs(new(y) - ref(y)) <= _ll_tol(fs)
        lp_jax = float(prob.log_posterior_from_y(jnp.asarray(y)))
        assert abs(new(y) - lp_jax) < 1e-6, (x[i_dv], new(y), lp_jax)
    assert n_nonmono >= 3, "no non-monotone point: the full-scan path is untested"


def test_fused_tau_freeze_time_check_falls_back(monkeypatch):
    """A fused kernel that disagrees with the reference on this spec is caught once at
    freeze time: the spec is pinned to the reference path with a warning, and every twin
    built from it (pool workers included) follows."""
    _needs_fused()
    import tahr.fastlike.model as fm

    good = fm.tau_fused
    monkeypatch.setattr(fm, "tau_fused", lambda *a: good(*a) * (1.0 - 1e-6))
    prob, pipe, spec, windows = _RESTRICTED_CASES["cgm_knots0_constant"]()
    with pytest.warns(RuntimeWarning, match="optical-depth kernel disagrees"):
        fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert fs.meta["fused_tau"] is False and fs.meta["fused_tau_check"] > 1e-8
    assert NumpyLogPosterior(fs)._tau_plan is None
    monkeypatch.undo()
    ys = prob.y_init[None, :] + 0.3 * np.random.default_rng(3).standard_normal(
        (4, prob.n_params))
    with NumpyPoolBackend(fs, n_processes=2) as pool:
        np.testing.assert_array_equal(pool(ys), NumpyLogPosterior(fs, fused_tau=False)(ys))


def test_fused_tau_unavailable_falls_back(monkeypatch):
    """No numba / TAHR_FASTLIKE_VOIGT=wofz: the default twin takes the reference path,
    and asking for the fused kernel explicitly is an error, not a silent fallback."""
    import tahr.fastlike.voigt as fv
    monkeypatch.setattr(fv, "_FUSED_OK", False)       # the cached availability verdict
    prob, pipe, spec, windows = _parity_case("chunked_marg_constant")
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert NumpyLogPosterior(fs)._tau_plan is None
    with pytest.raises(ValueError, match="fused kernel is unavailable"):
        NumpyLogPosterior(fs, fused_tau=True)


def test_fused_tau_wofz_env_subprocess():
    """TAHR_FASTLIKE_VOIGT=wofz selects scipy's wofz everywhere, fused kernel included."""
    import subprocess
    import sys
    code = ("from tahr.fastlike.voigt import voigt_backend, fused_tau_available;"
            "print(voigt_backend(), fused_tau_available())")
    env = {**os.environ, "TAHR_FASTLIKE_VOIGT": "wofz"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, timeout=300)
    assert out.stdout.split()[-2:] == ["wofz", "False"], out.stdout + out.stderr


def test_fused_tau_kernel_self_check():
    """The kernel's own synthetic check (a = 1e-6..2, damped core, |z|^2 = 112 boundary)."""
    _needs_fused()
    from tahr.fastlike.voigt import _fused_self_check
    assert _fused_self_check(atol=1e-14)


# ---------------------------------------------------------------------------
# The LSF of the model at the likelihood rows only (_SelLSF)
#
# m0 = LSF(e * c0) on the marginal path, and the whole model on the fixed-continuum and
# sampled-coefficient paths, as LSF(f_s)[sel] (static, precomputed) + the in-chunk
# response of the moving pixels, evaluated only at likelihood rows within the kernel's
# nonzero reach. Contract: the full chunked operator to rounding (1e-14 on O(1) inputs),
# the JAX operator to 1e-12, the log-posterior to the marginal rounding floor.
# ---------------------------------------------------------------------------
_SEL_CASES = list(_RESTRICTED_CASES) + ["chunked_mixed_kinds", "chunked_sampledcont",
                                        "chunked_derived_prior"]


def _model_at_eval(twin, x, e):
    """What the likelihood convolves at the eval pixels on this spec's path."""
    cont = twin.s.continuum
    if cont is None:
        return e
    if cont.marginal:
        return e * cont.c0_eval
    c0, B, _ = twin._continuum_parts(x)
    return e * (c0 + B @ twin._coef_values(x))


@pytest.mark.parametrize("case", _SEL_CASES)
def test_sel_lsf_matches_full_operator(case):
    mk = _RESTRICTED_CASES.get(case) or (lambda: _parity_case(case))
    prob, pipe, spec, windows = mk()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert fs.meta["sel_lsf_check"] <= 1e-13
    assert fs.meta.get("sel_lsf", True)
    new, ref = NumpyLogPosterior(fs), NumpyLogPosterior(fs, sel_lsf=False)
    assert new._sel_lsf is not None and ref._sel_lsf is None
    if fs.continuum is not None and fs.continuum.marginal:
        # every continuum-piece pixel is a static zero: only the rest moves
        assert new._sel_lsf.n_q == int(np.sum(fs.continuum.c0_eval != 0.0))
    rng = np.random.default_rng(13)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((12, prob.n_params))
    for y in ys:
        x, _ = new._y_to_x_and_logjac(y)
        vals = _model_at_eval(new, x, new._absorption(x))
        np.testing.assert_allclose(new._m_sel(vals), ref._m_sel(vals), rtol=0, atol=1e-14)
    np.testing.assert_allclose(new(ys), ref(ys), rtol=0, atol=_ll_tol(fs))


@pytest.mark.parametrize("case", ["dla_knots0_edge", "cgm_knots2_edge",
                                  "chunked_end_of_grid", "chunked_mixed_kinds",
                                  "chunked_sampledcont"])
def test_sel_lsf_matches_jax_operator(case):
    """Voigt-free: the twin's model at the likelihood rows vs the JAX InstrumentLSF on
    the same full-grid input (the twin's own e and continuum)."""
    mk = _RESTRICTED_CASES.get(case) or (lambda: _parity_case(case))
    prob, pipe, spec, windows = mk()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    twin = NumpyLogPosterior(fs)
    rng = np.random.default_rng(17)
    for y in prob.y_init[None, :] + 0.4 * rng.standard_normal((3, prob.n_params)):
        x, _ = twin._y_to_x_and_logjac(y)
        vals = _model_at_eval(twin, x, twin._absorption(x))
        full = np.ones(fs.n_wave)
        full[fs.eval_idx] = vals
        want = np.asarray(pipe.lsf(jnp.asarray(full)))[fs.sel_full]
        np.testing.assert_allclose(twin._m_sel(vals), want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("eval_set", ["reach", "hull"])
@pytest.mark.parametrize("case", ["chunked_end_of_grid", "chunked_end_of_grid_edge",
                                  "dla_knots3_edge", "cgm_knots0_edge", "chunk_tail_edge"])
def test_sel_lsf_operator_paths(case, eval_set):
    """The operator vs the full chunked LSF on the marginal spec AND on the same spec with
    the continuum dropped (Q = every eval pixel), on both eval sets (the legacy one keeps
    whole windows of overrunning chunks). "chunk_tail_edge" has likelihood rows within the
    kernel half-width of a chunk's end in "edge" mode: the fill term T_c(i) d[stop - 1]
    is nonzero there (everywhere else the windows sit well inside their chunks)."""
    import dataclasses
    mk = (_RESTRICTED_CASES[case] if case in _RESTRICTED_CASES
          else (lambda: _piece_free_chunk_tail_case(pad="edge")))
    prob, pipe, spec, windows = mk()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=False, eval_set=eval_set)
    for sp in (fs, dataclasses.replace(fs, continuum=None)):
        twin = NumpyLogPosterior(sp)
        assert twin._sel_lsf is not None
        assert twin.check_sel_lsf() <= 1e-13
        if case == "chunk_tail_edge":
            assert twin._sel_lsf.fills, "edge fill term not exercised"


def test_sel_lsf_pass_through_rows():
    """A likelihood row in no chunk that is also a moving pixel passes through (the full
    operator's tail restore). No builder makes one, so it is planted by hand."""
    import dataclasses
    prob, pipe, spec, windows = _RESTRICTED_CASES["dla_knots0_constant"]()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=False)
    in_chunk = np.zeros(fs.n_wave, bool)
    for st, sp in zip(fs.chunk_starts, fs.chunk_stops):
        in_chunk[st:sp] = True
    extra = np.flatnonzero(~in_chunk)[[0, -1]]
    assert not np.isin(extra, fs.sel_full).any()
    sel = np.sort(np.concatenate([fs.sel_full, extra]))
    ev = np.sort(np.concatenate([fs.eval_idx, extra]))
    pos = np.searchsorted(sel, fs.sel_full)
    flux, ivar = np.ones(sel.shape[0]), np.full(sel.shape[0], 1e4)
    flux[pos], ivar[pos] = fs.flux_sel, fs.inv_var_sel
    sp = dataclasses.replace(fs, continuum=None, sel_full=sel, eval_idx=ev,
                             wave_eval=np.asarray(spec.wave_aa, np.float64)[ev],
                             flux_sel=flux, inv_var_sel=ivar)
    twin = NumpyLogPosterior(sp)
    assert twin._sel_lsf.pt_rows.shape[0] == 2
    assert twin.check_sel_lsf() <= 1e-13


def test_sel_lsf_freeze_time_check_falls_back(monkeypatch):
    """A wrong operator is caught once at freeze time: the spec is pinned to the full
    chunked LSF with a warning, for every twin built from it (pool workers included)."""
    import tahr.fastlike.model as fm

    call = fm._SelLSF.__call__
    monkeypatch.setattr(fm._SelLSF, "__call__", lambda self, d: call(self, d) + 1e-6)
    prob, pipe, spec, windows = _RESTRICTED_CASES["dla_knots0_constant"]()
    with pytest.warns(RuntimeWarning, match="LSF at the likelihood rows disagrees"):
        fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    assert fs.meta["sel_lsf"] is False and fs.meta["sel_lsf_check"] > 1e-8
    assert NumpyLogPosterior(fs)._sel_lsf is None
    monkeypatch.undo()
    ys = prob.y_init[None, :] + 0.3 * np.random.default_rng(3).standard_normal(
        (4, prob.n_params))
    with NumpyPoolBackend(fs, n_processes=2) as pool:
        np.testing.assert_array_equal(pool(ys), NumpyLogPosterior(fs, sel_lsf=False)(ys))


# ---------------------------------------------------------------------------
# Spline basis batched across pieces (sampled knot LOCATIONS)
#
# Pieces with anchored edges, every interior location sampled, and the same knot count and
# boundary condition share one batched evaluation (_BasisGroup): row-wise min-gap
# projection, one LAPACK vector solve per (piece, column) -- the very call the per-column
# reference makes -- and the same per-element spline expressions. Contract: BITWISE equal
# to _piece_basis, hence a bitwise-equal log-posterior.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(_RESTRICTED_CASES) + ["chunked_sampledcont",
                                                            "identity_marg_locs"])
def test_batched_basis_bit_identical(case):
    mk = _RESTRICTED_CASES.get(case) or (lambda: _parity_case(case))
    prob, pipe, spec, windows = mk()
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    new, old = NumpyLogPosterior(fs), NumpyLogPosterior(fs, batched_basis=False)
    assert old._basis_groups is None
    sampled = [pi for pi, p in enumerate(fs.continuum.pieces)
               if p.loc_src and all(k == "x" for k, _ in p.loc_src)]
    grouped = sorted(pi for g in new._basis_groups for pi in g.pis)
    assert grouped == sampled                      # every sampled-location piece batched
    rng = np.random.default_rng(13)
    ys = prob.y_init[None, :] + 0.4 * rng.standard_normal((12, prob.n_params))
    # and points where knots collapse onto each other / an edge: the min-gap projection
    loc = [i for i, nm in enumerate(prob.param_names) if "_loc" in nm]
    for v in (-9.0, 9.0):
        y = prob.y_init.copy()
        y[loc] = v
        ys = np.vstack([ys, y])
    for y in ys:
        x, _ = new._y_to_x_and_logjac(y)
        for a, b in zip(new._bases(x), old._bases(x)):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(new(ys), old(ys))


def test_batched_basis_frozen_locations_fall_back():
    """Frozen knot locations keep the per-piece path (computed once, cached)."""
    prob, pipe, spec, windows = _RESTRICTED_CASES["cgm_knots2_constant"]()
    prob = build_problem(pipe, spec, windows, ordering=[VelocityOrder([0, 1])],
                         marginalize_continuum=True, sample_continuum_loc=False,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    fs = freeze_model_spec(prob, pipe, spec, windows, verify=True)
    twin = NumpyLogPosterior(fs)
    assert twin._basis_groups == ()
    ys = prob.y_init[None, :] + 0.3 * np.random.default_rng(1).standard_normal(
        (4, prob.n_params))
    np.testing.assert_array_equal(twin(ys), NumpyLogPosterior(fs, batched_basis=False)(ys))
