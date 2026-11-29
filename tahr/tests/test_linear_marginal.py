"""Tests for exact continuum-coefficient marginalization (tahr.linear_marginal).

Locks the Phase-2 gates:
1. Affine exactness — ``mosaic(λ) == c0 + B @ v`` and the full pipeline forward
   equals ``m0 + Mᵀ v`` including through the chunked InstrumentLSF in BOTH pad
   modes (the LSF affine-constant decomposition).
2. The marginal log-likelihood equals the dense Gaussian
   ``N(d; m0 + Mμ, Σd + M Σc Mᵀ)`` and the conditional matches the normal
   equations; conditional draws have the right mean/covariance.
3. The marginalized θ-posterior agrees with jointly sampling (θ, c) under the
   same Gaussian coefficient prior (quantile shifts ≤ 0.1 posterior σ).
4. The VarPro LM path recovers a known continuum, and summaries stay aligned.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

emcee = pytest.importorskip("emcee")
pytest.importorskip("arviz")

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
    mcmc_fit,
    physical_summary,
    piece_from_spectrum,
)
from tahr.bijectors import bounded, bounded_inv
from tahr.linear_marginal import (
    continuum_affine_parts,
    continuum_prior_arrays,
    draw_conditional_c,
    marginal_loglike,
    model_affine_parts,
)
from tahr.mcmc.problem import build_problem
from tahr.mcmc.sampler import EmceeSampler

_HI_BOUNDS = {"N_HI": (1e12, 1e17), "v": (-200.0, 200.0),
              "T": (1e3, 1e6), "b_other": (1.0, 80.0)}


def _absorber(logN=13.8, v=-10.0, T=2e4, b=12.0, freeze=()):
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b},
        N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_HI_BOUNDS, freeze=freeze)


def _set_coefs(piece, vals):
    raw = bounded_inv(jnp.asarray(np.asarray(vals, float)),
                      float(piece.coef_bounds[0]), float(piece.coef_bounds[1]))
    return eqx.tree_at(lambda p: p.knot_coef_raw, piece, jnp.asarray(raw))


def _coef_values(mosaic):
    vals = []
    for p in mosaic.pieces:
        vals.append(np.asarray(bounded(p.knot_coef_raw,
                                       float(p.coef_bounds[0]), float(p.coef_bounds[1]))))
    return np.concatenate(vals)


def _flat_spectrum(wave):
    return Spectrum.from_arrays(wave, np.ones_like(wave), np.full_like(wave, 0.01))


TRUTH_COEFS = (1.04, 0.97, 1.03, 0.99, 1.02)   # 3 interior knots + anchored edges


def _make_problem_ingredients(seed=5, n_px=700, lsf_mode=None, freeze=()):
    """Truth pipeline (absorber + wiggly continuum) + noisy spectrum + windows.

    ``freeze=("T",)`` freezes the (single-ion, hence non-identifiable) T so every
    sampled parameter is data-identified — needed by tests that compare posterior
    quantiles between two finite chains.
    """
    rng = np.random.default_rng(seed)
    wave = np.linspace(1209.0, 1222.0, n_px)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400.0, vmax=400.0)

    piece = piece_from_spectrum(
        _flat_spectrum(wave), rest_wavelength_aa=1215.67, z=0.0,
        velocity_domain_kms=(-500.0, 500.0), n_interior_knots=3)
    truth_piece = _set_coefs(piece, TRUTH_COEFS)
    mosaic = ContinuumMosaic(pieces=(truth_piece,))

    if lsf_mode is None:
        lsf = IdentityLSF()
    else:
        lsf = build_gaussian_lsf(wave, windows, fwhm_kms=12.0, pad_mode=lsf_mode)

    truth = AbsorptionPipeline(absorbers=(_absorber(freeze=freeze),),
                               continuum=mosaic, lsf=lsf)
    clean = np.asarray(truth._call_chunked(jnp.asarray(wave))
                       if not isinstance(lsf, IdentityLSF) else truth(jnp.asarray(wave)))
    sigma = np.full_like(wave, 0.008)
    flux = clean + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)

    init_piece = _set_coefs(piece, (1.0,) * 5)   # flat continuum init
    init = AbsorptionPipeline(
        absorbers=(_absorber(logN=13.6, v=-4.0, T=2e4, b=15.0, freeze=freeze),),
        continuum=ContinuumMosaic(pieces=(init_piece,)), lsf=lsf)
    return truth, init, spectrum, windows


# ---------------------------------------------------------------------------
# 1. Affine exactness
# ---------------------------------------------------------------------------

def test_continuum_affine_parts_exact():
    rng = np.random.default_rng(2)
    wave = np.linspace(1205.0, 1228.0, 900)          # includes out-of-domain pixels
    p1 = piece_from_spectrum(_flat_spectrum(wave), rest_wavelength_aa=1215.67, z=0.0,
                             velocity_domain_kms=(-350.0, 350.0), n_interior_knots=3)
    p2 = piece_from_spectrum(_flat_spectrum(wave), rest_wavelength_aa=1223.0, z=0.0,
                             velocity_domain_kms=(-250.0, 250.0), n_interior_knots=2,
                             bc_type="clamped")
    # randomize knot locations AND values — exactness must hold at any locations
    p1 = eqx.tree_at(lambda p: p.knot_loc_raw, p1,
                     p1.knot_loc_raw + 0.3 * rng.standard_normal(p1.knot_loc_raw.shape))
    p1 = _set_coefs(p1, [1.05, 0.94, 1.08, 1.01, 0.9])
    p2 = _set_coefs(p2, [0.93, 1.07, 0.96, 1.12])
    mosaic = ContinuumMosaic(pieces=(p1, p2))

    wave_j = jnp.asarray(wave)
    c0, B = continuum_affine_parts(mosaic, wave_j)
    v = _coef_values(mosaic)
    direct = np.asarray(mosaic(wave_j))
    affine = np.asarray(c0) + np.asarray(B) @ v
    np.testing.assert_allclose(affine, direct, atol=1e-12, rtol=0)


@pytest.mark.parametrize("pad_mode", ["constant", "edge"])
def test_model_affine_exact_through_lsf(pad_mode):
    truth, _, spectrum, windows = _make_problem_ingredients(lsf_mode=pad_mode)
    wave_j = jnp.asarray(spectrum.wave_aa)
    lsf = truth.lsf
    chunk_idx = jnp.asarray(lsf.chunk_indices_flat)
    lsf_base = lsf(jnp.zeros_like(wave_j))

    m0, M_rows = model_affine_parts(truth, wave_j, chunk_idx=chunk_idx, lsf_base=lsf_base)
    v = _coef_values(truth.continuum)
    affine = np.asarray(m0) + np.asarray(M_rows).T @ v
    direct = np.asarray(truth._call_chunked(wave_j))
    np.testing.assert_allclose(affine, direct, atol=1e-11, rtol=0)


def test_model_affine_exact_identity_lsf():
    truth, _, spectrum, windows = _make_problem_ingredients(lsf_mode=None)
    wave_j = jnp.asarray(spectrum.wave_aa)
    m0, M_rows = model_affine_parts(truth, wave_j)
    v = _coef_values(truth.continuum)
    affine = np.asarray(m0) + np.asarray(M_rows).T @ v
    direct = np.asarray(truth(wave_j))
    np.testing.assert_allclose(affine, direct, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# 2. Marginal identity + conditional
# ---------------------------------------------------------------------------

def test_marginal_matches_dense_gaussian():
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(7)
    m_px, n_c = 40, 3
    M = rng.standard_normal((m_px, n_c))
    mu = 1.0 + 0.1 * rng.standard_normal(n_c)
    sigma_c = rng.uniform(0.05, 0.2, n_c)
    sigma = rng.uniform(0.5, 1.5, m_px)
    m0 = rng.standard_normal(m_px)
    d = rng.standard_normal(m_px)

    ll, chat, L = marginal_loglike(
        jnp.asarray(d - m0), jnp.asarray(M), jnp.asarray(1.0 / sigma**2),
        jnp.asarray(mu), jnp.asarray(sigma_c))

    dense_cov = np.diag(sigma**2) + M @ np.diag(sigma_c**2) @ M.T
    ref = multivariate_normal.logpdf(d, mean=m0 + M @ mu, cov=dense_cov)
    np.testing.assert_allclose(float(ll), ref, rtol=1e-10)

    A = M.T @ np.diag(1.0 / sigma**2) @ M + np.diag(1.0 / sigma_c**2)
    b = M.T @ ((d - m0) / sigma**2) + mu / sigma_c**2
    np.testing.assert_allclose(np.asarray(chat), np.linalg.solve(A, b), rtol=1e-10)

    # conditional draws: mean and covariance match N(chat, A^-1)
    z = np.random.default_rng(8).standard_normal((40000, n_c))
    draws = np.asarray(draw_conditional_c(chat, L, jnp.asarray(z)))
    np.testing.assert_allclose(draws.mean(axis=0), np.asarray(chat), atol=4e-2)
    np.testing.assert_allclose(np.cov(draws.T), np.linalg.inv(A), rtol=0.08, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Marginalized vs joint sampling
# ---------------------------------------------------------------------------

def test_marginalized_matches_joint_sampling():
    # freeze the single-ion T: it is non-identifiable (b_NT-T ridge), and two
    # finite chains cannot agree on a prior-dominated ridge direction — that
    # would test mixing, not the marginalization identity.
    #
    # Locations are FROZEN here (sample_continuum_loc=False): with sampled
    # locations the JOINT control chain faces a c↔location funnel and its
    # marginals (including correlated θ dims like N) are measurably biased on
    # any practical budget — even initialized at the marginal equilibrium it
    # drains. Chain agreement is therefore only a valid instrument in the
    # frozen-location regime; the marginal's LOCATION dependence is verified at
    # the density level by test_marginal_loc_density_exact (importance-sampled
    # c-integral), which is stronger than any chain comparison.
    _, init, spectrum, windows = _make_problem_ingredients(seed=11, n_px=600,
                                                           freeze=("T",))
    cp = ContinuumPrior(sigma_frac=0.08)
    prob = build_problem(init, spectrum, windows, sample_continuum_loc=False,
                         marginalize_continuum=True, continuum_prior=cp)
    marg = prob.extras["marginal"]
    n_th = prob.n_params
    parts = marg["masked_parts_from_x"]
    mu = jnp.asarray(marg["mu"])
    sigc = jnp.asarray(marg["sigma_c"])
    n_c = int(mu.shape[0])

    mask = windows.to_pixel_mask(spectrum.wave_aa)
    sel = np.flatnonzero(mask)
    d_S = jnp.asarray(spectrum.flux[sel])
    s_S = jnp.asarray(spectrum.sigma[sel])

    lp_marg_y = prob.log_posterior_from_y
    ll_marg_x = prob.log_likelihood_from_x
    y2x = prob.y_to_x_full
    _HL2P = 0.5 * float(np.log(2.0 * np.pi))

    def lp_joint(y_ext):
        y_th, c = y_ext[:n_th], y_ext[n_th:]
        x = y2x(y_th)
        m0_S, M_S = parts(x)
        model = m0_S + M_S @ c
        ll = jnp.sum(-0.5 * ((model - d_S) / s_S) ** 2 - jnp.log(s_S) - _HL2P)
        lpc = jnp.sum(-0.5 * ((c - mu) / sigc) ** 2 - jnp.log(sigc) - _HL2P)
        theta_extra = lp_marg_y(y_th) - ll_marg_x(x)     # logjac + prior correction
        return ll + lpc + theta_extra

    lp_joint_batch = jax.jit(jax.vmap(lp_joint))

    # the joint control mixes slower (c↔loc funnel) — give both chains a budget
    # at which its θ-marginals are stable
    n_steps, burn, nw, seed = 2500, 900, 32, 3

    out_m = EmceeSampler().run(prob, n_walkers=nw, n_steps=n_steps, burn=burn,
                               seed=seed, moves="de", progress=False)
    xs_m = np.asarray(jax.vmap(y2x)(jnp.asarray(out_m.chain_y.reshape(-1, n_th))))

    rng = np.random.default_rng(seed)
    p0 = np.concatenate([
        prob.y_init[None, :] + 0.2 * rng.standard_normal((nw, n_th)),
        np.asarray(mu)[None, :] + 0.5 * np.asarray(sigc)[None, :]
        * rng.standard_normal((nw, n_c)),
    ], axis=1)
    joint = emcee.EnsembleSampler(
        nw, n_th + n_c,
        lambda batch: np.asarray(lp_joint_batch(jnp.asarray(batch))),
        vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
    joint.run_mcmc(p0, n_steps, progress=False)
    chain_j = joint.get_chain()[burn:, :, :n_th].reshape(-1, n_th)
    xs_j = np.asarray(jax.vmap(y2x)(jnp.asarray(chain_j)))

    for i, name in enumerate(prob.param_names):
        std = 0.5 * (xs_m[:, i].std() + xs_j[:, i].std())
        for q in (0.16, 0.5, 0.84):
            dq = abs(np.quantile(xs_m[:, i], q) - np.quantile(xs_j[:, i], q))
            assert dq <= 0.1 * std + 1e-12, (
                f"{name}: quantile {q} shifted {dq:.3g} > 0.1σ ({0.1 * std:.3g})")


def test_marginal_loc_density_exact():
    """Direct density-level check of the marginal's LOCATION dependence.

    At two states differing in knot location (deep tail vs core), the
    closed-form marginal log-likelihood must match a brute-force
    importance-sampled c-integral — a stronger verification than any chain
    comparison, and immune to the joint sampler's funnel mixing."""
    _, init, spectrum, windows = _make_problem_ingredients(seed=11, n_px=600,
                                                           freeze=("T",))
    prob = build_problem(init, spectrum, windows, marginalize_continuum=True,
                         continuum_prior=ContinuumPrior(sigma_frac=0.08))
    marg = prob.extras["marginal"]
    parts = marg["masked_parts_from_x"]
    mu = np.asarray(marg["mu"])
    sigc = np.asarray(marg["sigma_c"])
    sel = np.flatnonzero(windows.to_pixel_mask(spectrum.wave_aa))
    d_S = np.asarray(spectrum.flux[sel])
    s_S = np.asarray(spectrum.sigma[sel])
    W = 1.0 / s_S**2
    i0 = list(prob.param_names).index("continuum_0_loc0")
    dom_lo, dom_hi = prob.lo_axis[i0], prob.hi_axis[i0]

    x_base = np.asarray(prob.x_init, float)

    def marginal_and_mc(loc0):
        from tahr.linear_marginal import marginal_loglike
        x = x_base.copy()
        x[i0] = loc0
        x[i0:i0 + 3] = np.sort(x[i0:i0 + 3])          # keep the group ordered
        m0, M = parts(jnp.asarray(x))
        m0 = np.asarray(m0)
        M = np.asarray(M)
        ll, chat, L = marginal_loglike(jnp.asarray(d_S - m0), jnp.asarray(M),
                                       jnp.asarray(W), jnp.asarray(mu),
                                       jnp.asarray(sigc))
        chat = np.asarray(chat)
        Linv = np.linalg.inv(np.asarray(L))
        Lq = np.linalg.cholesky(2.0 * (Linv.T @ Linv))
        rng = np.random.default_rng(1)
        cs = chat[None, :] + rng.standard_normal((60_000, mu.size)) @ Lq.T
        resid = d_S[None, :] - m0[None, :] - cs @ M.T
        ll_j = (-0.5 * np.einsum("ij,j,ij->i", resid, W, resid)
                + 0.5 * np.sum(np.log(W)) - 0.5 * len(sel) * np.log(2 * np.pi))
        lpc = np.sum(-0.5 * ((cs - mu[None, :]) / sigc[None, :])**2
                     - np.log(sigc)[None, :] - 0.5 * np.log(2 * np.pi), axis=1)
        dq = cs - chat[None, :]
        sol = np.linalg.solve(Lq, dq.T).T
        logq = (-0.5 * np.sum(sol**2, axis=1) - np.sum(np.log(np.diag(Lq)))
                - 0.5 * mu.size * np.log(2 * np.pi))
        logw = ll_j + lpc - logq
        m = logw.max()
        return float(ll), m + np.log(np.mean(np.exp(logw - m)))

    lo_tail = dom_lo + 0.05 * (dom_hi - dom_lo)
    core = float(x_base[i0])
    cl_t, mc_t = marginal_and_mc(lo_tail)
    cl_c, mc_c = marginal_and_mc(core)
    # per-point IS bias/noise cancels in the difference; require the
    # location-DEPENDENCE to match tightly
    assert abs((cl_t - cl_c) - (mc_t - mc_c)) < 0.05, (
        f"marginal loc-dependence mismatch: closed Δ={cl_t - cl_c:.4f} "
        f"vs MC Δ={mc_t - mc_c:.4f}")


# ---------------------------------------------------------------------------
# 4. VarPro LM + end-to-end mcmc_fit
# ---------------------------------------------------------------------------

def test_varpro_lm_recovers_continuum():
    truth, init, spectrum, windows = _make_problem_ingredients(seed=13, lsf_mode="constant")
    res = least_squares_fit(init, spectrum, windows, max_steps=300,
                            marginalize_continuum=True)
    assert res.marginalized_continuum
    assert res.continuum_coef_hat is not None and res.continuum_coef_hat.shape == (5,)
    assert res.continuum_coef_cov.shape == (5, 5)
    assert res.continuum_coef_names == tuple(f"continuum_0_coef{k}" for k in range(5))

    wave_j = jnp.asarray(spectrum.wave_aa)
    mask = windows.to_pixel_mask(spectrum.wave_aa)
    # Compare over the data-constrained core only: between the ±400 km/s mask
    # edge and the ±500 km/s piece domain the knots are prior-dominated (no
    # pixels constrain them), so truth recovery there is not expected.
    vel = (spectrum.wave_aa / 1215.67 - 1.0) * 299792.458
    core = mask & (np.abs(vel) < 300.0)
    cont_fit = np.asarray(res.pipeline.continuum(wave_j))
    cont_true = np.asarray(truth.continuum(wave_j))
    assert np.max(np.abs(cont_fit - cont_true)[core]) < 0.015

    summary = physical_summary(res)
    for k in range(5):
        assert f"continuum_0_coef{k}" in summary
        assert np.isfinite(summary[f"continuum_0_coef{k}"]["sigma"])
    # absorber entries present and physically sane
    assert 13.0 < np.log10(summary["absorber_0_N_HI"]["value"]) < 15.0

    # comparison: plain (non-marginalized) LM lands on the same continuum
    res_plain = least_squares_fit(init, spectrum, windows, max_steps=300)
    cont_plain = np.asarray(res_plain.pipeline.continuum(wave_j))
    assert np.max(np.abs(cont_fit - cont_plain)[core]) < 0.015


def test_mcmc_fit_marginalized_smoke():
    _, init, spectrum, windows = _make_problem_ingredients(seed=17, n_px=500)
    res = least_squares_fit(init, spectrum, windows, max_steps=200,
                            marginalize_continuum=True)
    mc = mcmc_fit(res.pipeline, spectrum, windows,
                  marginalize_continuum=True, continuum_draws=40,
                  n_walkers=16, n_steps=150, burn=50, seed=0, progress=False)
    assert not any("coef" in n for n in mc.free_param_names)
    assert mc.continuum_samples is not None
    assert set(mc.continuum_samples) == {f"continuum_0_coef{k}" for k in range(5)}
    for arr in mc.continuum_samples.values():
        assert arr.shape == (40,) and np.all(np.isfinite(arr))
        assert 0.7 < np.median(arr) < 1.3
