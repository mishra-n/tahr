"""In-fit upper limits (user rule 2026-11-07): a non-detected ion sampled UNIFORM IN LINEAR N, limit = q95.45.

For a null measurement in the optically thin regime the likelihood is Gaussian in N with mean 0 and width
sigma_N = (sum (dF/dN / sigma)^2)^-1/2 (Fisher); a flat prior on N >= 0 makes the posterior a half-Gaussian,
whose 95.45 % point is exactly 2 sigma_N -- the meaning of the old 2 sigma_W equivalent-width limits. These
tests check that tahr's sampling problem realises that posterior: the density on the log10 N axis must be
L(N) * N (the +ln10*x term), and its q95.45 must land on 2 sigma_N.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tahr import AbsorptionPipeline, LineWindowSet, Spectrum, build_gaussian_lsf, build_voigt_absorber
from tahr.mcmc.priors import ParamPrior, PriorSpec
from tahr.mcmc.problem import build_problem

jax.config.update("jax_enable_x64", True)

WAVE = np.linspace(1208.0, 1223.0, 900)
SIGMA = 0.02
WIN = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)


def _pipe(N):
    a = build_voigt_absorber(line_tempnames=["HI_1215"], z=0.0, broadening_spec={"kind": "frozen", "b_kms": 20.0},
                             N_initial={"HI": float(N)}, v_initial=0.0,
                             bounds={"N_HI": (1e8, 1e17), "v": (-50.0, 50.0)}, freeze=("v",))
    lsf = build_gaussian_lsf(WAVE, WIN, fwhm_kms=18.0, pad_mode="constant")
    return AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=lsf)


def _model(N):
    return np.asarray(_pipe(N)._call_chunked(jnp.asarray(WAVE)))


def _problem(scale):
    spec = Spectrum.from_arrays(WAVE, np.ones_like(WAVE), np.full_like(WAVE, SIGMA))   # noise-free null
    pr = PriorSpec(by_name={"absorber_0_N_HI": ParamPrior(scale=scale)})
    return build_problem(_pipe(1e11), spec, WIN, priors=pr)


def _posterior_on_x(prob):
    """Normalized posterior density on x = log10 N from the problem's own y-space log-posterior."""
    ys = np.linspace(-14.0, 14.0, 40001)
    lp = np.asarray(jax.vmap(prob.log_posterior_from_y)(jnp.asarray(ys[:, None])))
    xs = np.asarray(jax.vmap(prob.y_to_x_full)(jnp.asarray(ys[:, None])))[:, 0]
    ok = np.isfinite(lp)
    ys, lp, xs = ys[ok], lp[ok], xs[ok]
    w = np.exp(lp - lp.max()) * np.gradient(ys)      # mass per y cell (lp is already a density in y)
    return xs, w / w.sum()


def _sigma_N():
    eps = 1e9
    k = (_model(1e8 + eps) - _model(1e8)) / eps      # dF/dN in the thin limit
    m = np.zeros(WAVE.size, bool)
    lo, hi = 1215.67 * (1 - 300 / 299792.458), 1215.67 * (1 + 300 / 299792.458)
    m[(WAVE >= lo) & (WAVE <= hi)] = True
    return 1.0 / np.sqrt(np.sum((k[m] / SIGMA) ** 2))


def test_prior_spec_records_uniform():
    prob = _problem("linear")
    assert prob.prior_spec["absorber_0_N_HI"].startswith("Uniform(")


def test_linear_minus_log_is_ln10_x():
    """Same y -> same x; the two log-posteriors differ by ln10 * x + const and nothing else."""
    pl, pg = _problem("linear"), _problem("log")
    ys = jnp.linspace(-6.0, 6.0, 41)[:, None]
    d = np.asarray(jax.vmap(pl.log_posterior_from_y)(ys) - jax.vmap(pg.log_posterior_from_y)(ys))
    x = np.asarray(jax.vmap(pl.y_to_x_full)(ys))[:, 0]
    resid = d - np.log(10.0) * x
    assert np.ptp(resid) < 1e-8, np.ptp(resid)


def test_null_q9545_is_two_sigma():
    xs, w = _posterior_on_x(_problem("linear"))
    order = np.argsort(xs)
    cdf = np.cumsum(w[order])
    x95 = float(np.interp(0.9545, cdf, xs[order]))
    sig = _sigma_N()
    ratio = 10.0 ** x95 / (2.0 * sig)
    # the thin-limit linearisation is the only approximation (tau_0 at 2 sigma_N is ~0.05 here)
    assert abs(ratio - 1.0) < 0.03, (10.0 ** x95, 2.0 * sig, ratio)
    # the low tail is the half-Gaussian's own (P(N < 0.02 sigma_N) = erf(0.02/sqrt 2) = 0.016), not prior mass
    # piled on the floor as a log-uniform prior would put it: the limit does not depend on the floor
    from math import erf, sqrt
    low = float(w[xs < np.log10(0.02 * sig)].sum())
    assert abs(low - erf(0.02 / sqrt(2.0))) < 2e-3, low
