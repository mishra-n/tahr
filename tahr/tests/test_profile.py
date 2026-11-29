"""Tests for tahr.mcmc.profile.

Two tests carry the weight:

* :func:`test_gaussian_profile_recovers_analytic_sigma` -- a Gaussian likelihood has an
  exactly parabolic profile whose Delta(lnL)=0.5 crossing is exactly 1 sigma, so the
  estimator is checked against a known truth rather than against itself.
* :func:`test_chain_profile_is_calibrated_at_low_D_and_REFUSES_at_high_D` -- pins BOTH the
  regime where the chain-based estimator works and the regime where it collapses, so neither
  can later be "fixed" by loosening a tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest

from tahr.mcmc.profile import (DELTA_LNL, d_eff_from_loglik, maxbin_bias,
                               profile_1d, profile_all)


def test_threshold_table_matches_wilks():
    chi2 = pytest.importorskip("scipy.stats").chi2
    assert DELTA_LNL["68"] == pytest.approx(chi2.ppf(0.6827, 1) / 2, abs=1e-3)
    assert DELTA_LNL["95"] == pytest.approx(chi2.ppf(0.95, 1) / 2, abs=1e-3)
    assert DELTA_LNL["99"] == pytest.approx(chi2.ppf(0.99, 1) / 2, abs=1e-3)
    # The one-sided 95% limit uses chi2.ppf(0.90, 1), NOT ppf(0.95, 1). Using the two-sided
    # value for an upper limit inflates it; this asserts they stay distinct.
    assert DELTA_LNL["95_upper"] == pytest.approx(chi2.ppf(0.90, 1) / 2, abs=1e-3)
    assert DELTA_LNL["95_upper"] < DELTA_LNL["95"]


def test_gaussian_profile_recovers_analytic_sigma():
    rng = np.random.default_rng(0)
    mu, sigma = 3.0, 0.75
    v = rng.normal(mu, sigma, size=400_000)
    L = -0.5 * ((v - mu) / sigma) ** 2

    r = profile_1d(v, L, name="x", nbins=61)
    assert r is not None
    assert r.best == pytest.approx(mu, abs=0.1)

    lo, hi = r.bounds("68")
    assert lo == pytest.approx(mu - sigma, abs=0.12)
    assert hi == pytest.approx(mu + sigma, abs=0.12)

    lo95, hi95 = r.bounds("95")           # Delta chi2 = 3.841 -> 1.96 sigma
    assert lo95 == pytest.approx(mu - 1.96 * sigma, abs=0.2)
    assert hi95 == pytest.approx(mu + 1.96 * sigma, abs=0.2)


def test_d_eff_recovers_nuisance_dimension():
    """2*Var(logL) measures the nuisance dimension with no theory input."""
    rng = np.random.default_rng(7)
    for D in (4, 12, 25):
        th = rng.normal(0.0, 1.0, size=(100_000, D))
        L = -0.5 * (th ** 2).sum(axis=1)
        assert d_eff_from_loglik(L) == pytest.approx(D, rel=0.05)


def test_maxbin_bias_grows_with_dimension_not_draws():
    assert maxbin_bias(25, 50_000) > 2.0
    assert maxbin_bias(85, 50_000) > 10 * maxbin_bias(4, 50_000)
    assert maxbin_bias(4, 5_000) < 0.1


def test_chain_profile_is_calibrated_at_low_D_and_REFUSES_at_high_D():
    """Pin BOTH the working regime and the failure.

    Truth for l = -|theta|^2/2 is 68% = [-1, 1] exactly, at any D. Measured: width/truth is
    0.99 at D=4, 0.49 at D=16, and the interval COLLAPSES TO A SINGLE BIN at D>=25 -- with a
    perfect 400k-draw chain. Real multi-component fits carry 24-85 sampled parameters, so
    the high-D branch is the normal case and `reliable()` must say so.
    """
    rng = np.random.default_rng(8)

    th = rng.normal(0.0, 1.0, size=(400_000, 4))
    L = -0.5 * (th ** 2).sum(axis=1)
    r4 = profile_1d(th[:, 0], L, nbins=40)
    assert r4.reliable("68")
    lo, hi = r4.bounds("68")
    assert lo == pytest.approx(-1.0, abs=0.15) and hi == pytest.approx(1.0, abs=0.15)

    for D in (25, 85):
        th = rng.normal(0.0, 1.0, size=(400_000, D))
        L = -0.5 * (th ** 2).sum(axis=1)
        rD = profile_1d(th[:, 0], L, nbins=40)
        assert rD is not None
        assert not rD.reliable("68"), f"D={D} must be refused, not reported"
        assert rD.d_eff == pytest.approx(D, rel=0.1)


def test_profile_is_a_lower_bound_on_the_envelope():
    rng = np.random.default_rng(1)
    v = rng.normal(0.0, 1.0, size=200_000)
    L = -0.5 * v ** 2
    few = profile_1d(v[:5_000], L[:5_000], nbins=41)
    many = profile_1d(v, L, nbins=41)
    lo_f, hi_f = few.bounds("68")
    lo_m, hi_m = many.bounds("68")
    assert lo_m <= lo_f + 0.15
    assert hi_m >= hi_f - 0.15


def test_unbounded_side_reports_inf():
    rng = np.random.default_rng(2)
    v = rng.uniform(0.0, 10.0, size=100_000)
    lo, hi = profile_1d(v, np.zeros_like(v), nbins=40).bounds("68")
    assert lo == -np.inf and hi == np.inf


def test_one_sided_limit_is_tighter_than_two_sided():
    rng = np.random.default_rng(3)
    v = rng.normal(0.0, 1.0, size=200_000)
    r = profile_1d(v, -0.5 * v ** 2, nbins=61)
    assert r.bounds("95_upper")[1] < r.bounds("95")[1]


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="draw-for-draw"):
        profile_1d(np.zeros(10), np.zeros(11))


def test_too_sparse_returns_none():
    assert profile_1d(np.zeros(4), np.zeros(4)) is None


def test_profile_all_maps_names():
    rng = np.random.default_rng(5)
    n = 50_000
    a = rng.normal(0.0, 1.0, n)
    b = rng.normal(5.0, 2.0, n)
    L = -0.5 * a ** 2 - 0.5 * ((b - 5.0) / 2.0) ** 2
    out = profile_all({"a": a, "b": b}, L, nbins=41)
    assert set(out) == {"a", "b"}
    assert out["a"].best == pytest.approx(0.0, abs=0.15)
    assert out["b"].best == pytest.approx(5.0, abs=0.3)


def test_profile_beats_the_marginal_on_a_volume_suppressed_parameter():
    """The situation the module exists for: a hidden-component geometry.

    The likelihood is flat in x up to xmax, but large x is reachable only for small b, and b
    has a wide uniform prior. The MARGINAL on x is then suppressed at large x purely by
    volume; the PROFILE is flat out to xmax.
    """
    rng = np.random.default_rng(6)
    n = 400_000
    b = rng.uniform(0.0, 1.0, n)
    xmax = 10.0
    x = rng.uniform(0.0, 1.0, n) * xmax * (1.0 - b)
    r = profile_1d(x, np.zeros(n), nbins=60)
    _, hi_prof = r.bounds("68")
    assert hi_prof == np.inf or hi_prof > 0.7 * xmax
    assert float(np.percentile(x, 84)) < 0.5 * xmax


# --------------------------------------------------------------------------------------
# exact (re-optimized) profile
# --------------------------------------------------------------------------------------

def _stub(n, loglik_fn, lo=-8.0, hi=8.0):
    """Minimal stand-in for SamplingProblem: only what profile_exact touches."""
    class _P:
        n_params = n
        lo_axis = lo * np.ones(n)
        hi_axis = hi * np.ones(n)
        x_init = np.zeros(n)
        derived_broadening = ()
        param_names = tuple(f"p{i}" for i in range(n))
        log_likelihood_from_x = staticmethod(loglik_fn)
    return _P()


def test_profile_exact_recovers_the_parabola_at_any_dimension():
    """The test that distinguishes profile_exact from profile_1d.

    For l = -|theta|^2/2 the profile in theta_0 is exactly -theta_0^2/2 at EVERY dimension.
    profile_1d collapses at D >= 25 (above); profile_exact must not, because it re-optimizes
    rather than relying on what a chain happened to visit.
    """
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_exact

    for D in (4, 30):
        grid = np.linspace(-2.0, 2.0, 9)
        r = profile_exact(_stub(D, lambda x: -0.5 * jnp.sum(x ** 2)), 0, grid)
        assert np.allclose(r.loglik, -0.5 * grid ** 2, atol=1e-5), f"D={D}"
        assert r.multistart_ok() and r.n_failed() == 0


def test_profile_exact_matches_the_analytic_gaussian_profile():
    """For a GAUSSIAN the profile and the marginal coincide -- assert the right thing.

    Recorded because an earlier version of this test asserted the profile sigma was
    ``1/sqrt(P00)``, which is the CONDITIONAL sigma. Maximizing the quadratic form over the
    nuisance block gives the Schur complement ``P00 - P0r Prr^-1 Pr0 = 1/[P^-1]00``, so the
    profile crossing sits at ``sqrt([P^-1]00)`` -- exactly the marginal sigma. Profile and
    marginal differ only for NON-Gaussian posteriors, which
    ``test_profile_beats_the_marginal_on_a_volume_suppressed_parameter`` covers.
    """
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_exact

    n, rho = 6, 0.6
    P = np.eye(n) + rho * (np.ones((n, n)) - np.eye(n))
    prob = _stub(n, lambda x, Pj=jnp.asarray(P): -0.5 * x @ Pj @ x)

    step = 0.1
    grid = np.arange(-3.0, 3.0 + 0.5 * step, step)
    r = profile_exact(prob, 0, grid)
    assert r.n_failed() == 0 and r.multistart_ok()

    schur = P[0, 0] - P[0, 1:] @ np.linalg.solve(P[1:, 1:], P[1:, 0])
    assert np.allclose(r.loglik, -0.5 * schur * grid ** 2, atol=1e-6)

    sd = float(np.sqrt(np.linalg.inv(P)[0, 0]))       # == 1/sqrt(schur)
    lo_p, hi_p = r.bounds("68")
    assert (hi_p - lo_p) / 2.0 == pytest.approx(sd, abs=step)


def test_profile_exact_flags_a_point_below_the_chain_floor():
    """The free gate that caught a stalling optimizer on real data.

    The chain's best draw at a grid point is a LOWER BOUND on the profile by construction, so
    a profile below it is a failed optimization, not a tighter constraint.
    """
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_exact

    prob = _stub(3, lambda x: -0.5 * jnp.sum(x ** 2), lo=-5.0, hi=5.0)
    grid = np.linspace(-1.0, 1.0, 5)
    r = profile_exact(prob, 0, grid, chain_floor=np.full(len(grid), 1e3))
    assert all(st == "below-chain-floor" for st in r.status)
    r2 = profile_exact(prob, 0, grid, chain_floor=np.full(len(grid), -1e3))
    assert r2.n_failed() == 0


def test_profile_exact_refuses_out_of_box_grid_points():
    """Clipping would return duplicate boundary values that read as a flat unbounded top."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_exact

    class _P:
        n_params = 2
        lo_axis = np.array([-1.0, -5.0])
        hi_axis = np.array([1.0, 5.0])
        x_init = np.zeros(2)
        derived_broadening = ()
        param_names = ("a", "b")
        log_likelihood_from_x = staticmethod(lambda x: -0.5 * jnp.sum(x ** 2))

    grid = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    r = profile_exact(_P(), 0, grid)
    assert r.status[0] == "infeasible" and r.status[-1] == "infeasible"
    assert np.isnan(r.loglik[0]) and np.isnan(r.loglik[-1])
    assert np.all(np.isfinite(r.loglik[1:4]))


def test_profile_sum_recovers_the_analytic_sum_profile():
    """Analytic check for the summed profile.

    Make the CONSTRAINT linear by writing the likelihood in the LINEAR columns u = 10**x:
    ``logL = -0.5 * sum_i ((u_i - mu_i)/s_i)^2``. The constraint ``sum u = U`` is then linear,
    Lagrange gives ``u_i = mu_i + lam s_i^2`` with ``lam = (U - M)/S2``, so

        profile(T) = -0.5 * (10**T - M)^2 / S2,     M = sum mu_i,  S2 = sum s_i^2

    an exact parabola in 10**T at ANY nuisance dimension. Catches a missing ln10, a sum done
    in the wrong space, and a gauge fix that loses feasible points (profile comes out low).
    """
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_sum

    m, n_extra = 3, 4
    n = m + n_extra
    mu = np.array([2.0e2, 5.0e2, 3.0e2])
    sd = np.array([40.0, 60.0, 50.0])
    M, S2 = float(mu.sum()), float((sd ** 2).sum())

    class _P:
        n_params = n
        lo_axis = np.concatenate([np.full(m, 0.0), np.full(n_extra, -5.0)])
        hi_axis = np.concatenate([np.full(m, 6.0), np.full(n_extra, 5.0)])
        axis_log = np.array([True] * m + [False] * n_extra)
        x_init = np.concatenate([np.log10(mu), np.zeros(n_extra)])
        derived_broadening = ()
        ordered_groups = ()
        param_names = tuple([f"absorber_{i}_N_HI" for i in range(m)]
                            + [f"q{i}" for i in range(n_extra)])

        @staticmethod
        def log_likelihood_from_x(x):
            u = 10.0 ** x[:m]
            return (-0.5 * jnp.sum(((u - jnp.asarray(mu)) / jnp.asarray(sd)) ** 2)
                    - 0.5 * jnp.sum(x[m:] ** 2))

    grid = np.log10(np.linspace(0.75 * M, 1.25 * M, 9))
    r = profile_sum(_P(), np.arange(m), grid)

    assert r.n_failed() == 0, r.status
    # the constraint is satisfied by construction, not approximately
    assert r.constraint_error() < 1e-10
    want = -0.5 * (10.0 ** grid - M) ** 2 / S2
    assert np.allclose(r.loglik, want, atol=1e-4), f"{r.loglik} != {want}"


def test_profile_sum_with_one_index_matches_profile_exact():
    """m = 1 degenerates to fixing that coordinate; cross-checks the new path."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tahr.mcmc.profile import profile_exact, profile_sum

    n = 4

    class _P:
        n_params = n
        lo_axis = np.full(n, 0.0)
        hi_axis = np.full(n, 4.0)
        axis_log = np.array([True] + [False] * (n - 1))
        x_init = np.full(n, 2.0)
        derived_broadening = ()
        ordered_groups = ()
        param_names = tuple(["absorber_0_N_HI"] + [f"q{i}" for i in range(n - 1)])
        log_likelihood_from_x = staticmethod(
            lambda x: -0.5 * jnp.sum((x - 2.0) ** 2))

    grid = np.linspace(1.0, 3.0, 7)
    a = profile_sum(_P(), np.array([0]), grid).loglik
    b = profile_exact(_P(), 0, grid).loglik
    assert np.allclose(a, b, atol=1e-6), f"{a} != {b}"


def test_support_indicator_is_an_indicator_not_a_density():
    """Regression for a bug that made every profile point fail its chain-floor gate.

    `derived_log_prior` returns a log-DENSITY (log_norm + 2 log b_ref - 0.5 log f_turb
    - log T - log b_NT). Adding it to the likelihood profiles `likelihood x prior`, whose
    value is not comparable with a log-likelihood computed anywhere else -- and whose
    `-0.5 log f_turb` term actively rewards driving f_turb down. The profile needs the
    (T, b_NT) rectangle as a HARD CONSTRAINT and nothing else, so inside the support the
    objective must be EXACTLY the likelihood: indicator == 0, not a constant, not a shape.
    """
    jnp = pytest.importorskip("jax").numpy
    from tahr.fastlike.broadening_prior import DerivedBroadeningPrior, derived_log_prior
    from tahr.mcmc.profile import support_indicator

    t = DerivedBroadeningPrior(
        absorber=0, i_b_ref=0, i_f_turb=1, ref_mass_amu=1.008, thermal_b_coef=0.12849,
        T_log=True, T_lo=3e3, T_hi=1e5, bNT_log=False, bNT_lo=2.0, bNT_hi=60.0,
        log_norm=0.0, fill_fraction=1.0)

    # a point comfortably inside the rectangle
    x_in = jnp.asarray([25.0, 0.3])
    assert float(support_indicator((t,), x_in, jnp)) == 0.0
    # ...where the DENSITY is emphatically not zero -- that difference is the bug
    assert abs(float(derived_log_prior((t,), x_in, jnp))) > 1.0

    # f_turb -> 0 drives b_NT below its floor: outside the support
    x_out = jnp.asarray([25.0, 1e-8])
    assert float(support_indicator((t,), x_out, jnp)) == -np.inf


def _illcond_problem(D=58, cond=1.3e5, seed=0):
    """Gaussian whose covariance has the conditioning measured on a real multi-component fit.

    The real posterior spans parameter sd 4.4e-2 .. 9.5 (ratio 210) because b is in km/s
    while log N is in dex, giving cond(cov) = 1.3e5 -- of which only ~232 survives
    per-parameter scaling. This reproduces that structure: log-spaced scales plus modest
    correlation, so the difficulty is METRIC, not degeneracy.
    """
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    s = np.logspace(0, np.log10(np.sqrt(cond)), D) * 4.4e-2
    A = rng.normal(size=(D, D)) / np.sqrt(D)
    R = np.eye(D) + 0.25 * (A @ A.T) / np.max(np.abs(A @ A.T))
    R = R / np.sqrt(np.outer(np.diag(R), np.diag(R)))
    C = np.outer(s, s) * R
    P = np.linalg.inv(C)

    class _P:
        n_params = D
        lo_axis = -60.0 * np.ones(D)
        hi_axis = 60.0 * np.ones(D)
        x_init = np.zeros(D)
        derived_broadening = ()
        ordered_groups = ()
        param_names = tuple(f"p{i}" for i in range(D))
        log_likelihood_from_x = staticmethod(
            lambda x, Pj=jnp.asarray(P): -0.5 * x @ Pj @ x)
    schur = P[0, 0] - P[0, 1:] @ np.linalg.solve(P[1:, 1:], P[1:, 0])
    return _P(), s, float(schur), float(np.linalg.cond(C))


def test_illconditioning_alone_does_NOT_break_the_optimizer():
    """Rules OUT the scaling hypothesis -- kept because scaling is the natural first suspect.

    A real multi-component posterior covariance had cond = 1.3e5, driven almost entirely by
    unit mismatch (parameter sd spans 4.4e-2 to 9.5 because b is km/s and log N is dex);
    per-parameter scaling reduces it to 232. That looked like the reason `profile_exact` stalled on the
    real problem, so this testbed was built to reproduce the failure before fixing it.

    It does not reproduce it. Unpreconditioned L-BFGS-B recovers the analytic parabola to
    ~1e-5 at cond 1.3e5 and D=58. Conditioning at this level is NOT what breaks the real
    problem, so preconditioning would have been a no-op dressed up as a fix. The remaining
    suspects are non-convexity and multimodality of the true likelihood -- consistent with
    the measured 631-nat spread BETWEEN starts, which is a signature of different basins
    rather than of slow convergence toward one.
    """
    pytest.importorskip("jax")
    from tahr.mcmc.profile import profile_exact

    prob, s, schur, cond = _illcond_problem()
    assert cond > 1e4, f"testbed is not ill-conditioned enough: {cond:.2e}"
    sd = float(1.0 / np.sqrt(schur))
    grid = np.linspace(-2.0 * sd, 2.0 * sd, 9)
    r = profile_exact(prob, 0, grid)
    want = -0.5 * schur * grid ** 2
    assert np.allclose(r.loglik, want, atol=1e-3), \
        f"max err {np.max(np.abs(r.loglik - want)):.2e}"
    assert r.n_failed() == 0


def test_multimodality_DOES_break_a_single_start_and_multistart_fixes_it():
    """The surviving hypothesis, in a controlled setting.

    A likelihood with two well-separated basins: a single start from the wrong side returns
    the local optimum, and the profile is wrong by far more than any threshold. Seeding from
    both basins recovers the true (upper-envelope) profile. This is the structure the real
    problem has -- c1a/c1b are non-identifiable and their chain is documented as mode-split.
    """
    jnp = pytest.importorskip("jax").numpy
    from tahr.mcmc.profile import profile_exact

    D = 6
    # two Gaussian bumps in the nuisance coordinate x1, the taller one far from x_init
    class _P:
        n_params = D
        lo_axis = -20.0 * np.ones(D)
        hi_axis = 20.0 * np.ones(D)
        x_init = np.zeros(D)
        derived_broadening = ()
        ordered_groups = ()
        param_names = tuple(f"p{i}" for i in range(D))

        @staticmethod
        def log_likelihood_from_x(x):
            near = -0.5 * ((x[1] - 1.0) ** 2) - 0.5 * x[0] ** 2
            far = 3.0 - 0.5 * ((x[1] - 12.0) ** 2) - 0.25 * x[0] ** 2
            return jnp.logaddexp(near * 4.0, far * 4.0) / 4.0 - 0.5 * jnp.sum(x[2:] ** 2)

    grid = np.linspace(-2.0, 2.0, 9)
    lone = profile_exact(_P(), 0, grid)                       # x_init only -> near basin
    seeds = np.tile(np.array([0.0, 12.0] + [0.0] * (D - 2)), (len(grid), 1))
    both = profile_exact(_P(), 0, grid, seed_x=seeds)         # a seed in the far basin

    # the far basin is genuinely better everywhere, so seeding it must raise the profile
    assert np.all(both.loglik >= lone.loglik - 1e-9)
    assert float(np.max(both.loglik - lone.loglik)) > 1.0, \
        "multi-start made no difference; testbed is not actually bimodal"
