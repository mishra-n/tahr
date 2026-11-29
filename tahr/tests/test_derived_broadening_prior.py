"""Priors stated on the derived (T, b_NT) while sampling (b_ref, f_turb)."""

import platform

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from tahr.broadening import THERMAL_B_COEF as C  # noqa: E402
from tahr.broadening import turbfrac_to_b_turb, turbfrac_to_T  # noqa: E402
from tahr.fastlike.broadening_prior import (  # noqa: E402
    build_derived_prior,
    derived_log_prior,
)


def _term(T_log=True, T_lo=3e3, T_hi=3e4, b_log=False, b_lo=0.0, b_hi=25.0, m=1.008):
    return build_derived_prior(
        absorber=0, i_b_ref=0, i_f_turb=1, ref_mass_amu=m, thermal_b_coef=C,
        T_log=T_log, T_lo=T_lo, T_hi=T_hi, bNT_log=b_log, bNT_lo=b_lo, bNT_hi=b_hi)


def _box(T_lo, T_hi, b_lo, b_hi, m=1.008):
    return (np.sqrt(C**2 * T_lo / m + b_lo**2), np.sqrt(C**2 * T_hi / m + b_hi**2))


# --- T2: the Jacobian itself -------------------------------------------------

def test_jacobian_matches_autodiff():
    """|d(T,b_NT)/d(b_ref,f)| == b^2*m/(C^2*sqrt(f)), the whole basis of the feature."""
    m = 1.008

    def fwd(p):
        return jnp.array([turbfrac_to_T(p[0], p[1], m), turbfrac_to_b_turb(p[0], p[1])])

    rng = np.random.default_rng(0)
    b = rng.uniform(1.0, 120.0, 200)
    f = rng.uniform(1e-4, 1.0 - 1e-6, 200)
    for bi, fi in zip(b, f):
        got = float(jnp.linalg.det(jax.jacfwd(fwd)(jnp.array([bi, fi]))))
        want = bi * bi * m / (C**2 * np.sqrt(fi))
        assert got == pytest.approx(want, rel=1e-11)


def test_inverse_map_round_trips():
    rng = np.random.default_rng(1)
    m = 1.008
    for T, bNT in zip(rng.uniform(1e3, 1e6, 100), rng.uniform(0.0, 40.0, 100)):
        b2 = C**2 * T / m + bNT**2
        b, f = np.sqrt(b2), bNT**2 / b2
        assert float(turbfrac_to_T(b, f, m)) == pytest.approx(T, rel=1e-12)
        assert float(turbfrac_to_b_turb(b, f)) == pytest.approx(bNT, rel=1e-12)


# --- the density is a density ------------------------------------------------

@pytest.mark.parametrize(
    "T_log,T_lo,T_hi,b_log,b_lo,b_hi",
    [(True, 3e3, 3e4, False, 0.0, 25.0),      # log-uniform T, uniform b_NT
     (False, 3e3, 3e4, False, 0.0, 25.0),
     (True, 3e3, 3e4, True, 1.0, 25.0),
     (False, 1e3, 1e6, False, 0.0, 30.0)])
def test_density_integrates_to_one(T_log, T_lo, T_hi, b_log, b_lo, b_hi):
    """Catches any error in log|J| or in the normalisation, together.

    Integrated in u = sqrt(f) (df = 2u du): the exact density carries an
    integrable f^(-1/2) spike, and a uniform grid in f cannot resolve it.
    """
    t = _term(T_log, T_lo, T_hi, b_log, b_lo, b_hi)
    lo, hi = _box(T_lo, T_hi, b_lo, b_hi)
    n = 4000
    bb, uu = np.linspace(lo, hi, n), np.linspace(0.0, 1.0, n)
    B, U = np.meshgrid(bb, uu, indexing="ij")
    x = np.stack([B.ravel(), (U**2).ravel()])
    dens = np.exp(derived_log_prior((t,), x, np).reshape(n, n)) * 2.0 * U
    integral = np.trapezoid(np.trapezoid(dens, uu, axis=1), bb)
    assert integral == pytest.approx(1.0, abs=2e-3)


def test_support_is_hard_and_exact():
    t = _term()
    inside = float(derived_log_prior((t,), np.array([13.0, 0.30]), np))
    assert np.isfinite(inside)
    for b, f in [(60.0, 0.30), (13.0, 0.95), (4.0, 0.30)]:   # T high, b_NT high, T low
        assert derived_log_prior((t,), np.array([b, f]), np) == -np.inf


def test_f_to_zero_is_finite_not_pinning():
    """bounded() underflows to exactly 0.0 for y <~ -745; an unfloored -0.5*log(f)
    would be +inf there and would pin an ensemble walker forever."""
    t = _term(b_lo=0.0)
    vals = [float(derived_log_prior((t,), np.array([13.0, f]), np))
            for f in (1e-300, 1e-320, 0.0)]
    assert all(np.isfinite(v) for v in vals)
    assert len(set(vals)) == 1                      # all clamp to the same finite value


# --- one kernel, two array modules -------------------------------------------

def test_numpy_and_jax_backends_agree_exactly():
    t = _term()
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(4.0, 50.0, 2000), rng.uniform(0.0, 1.0, 2000)])
    a = np.asarray(derived_log_prior((t,), pts, np))
    b = np.asarray(derived_log_prior((t,), jnp.asarray(pts), jnp))
    assert np.array_equal(np.isneginf(a), np.isneginf(b))     # same support
    fin = np.isfinite(a)
    assert fin.sum() > 100
    if platform.machine().lower() in ("x86_64", "amd64"):
        np.testing.assert_array_equal(a[fin], b[fin])         # bit-identical, not just close
    else:                                                     # other CPUs/XLA builds: a few ulp
        np.testing.assert_allclose(a[fin], b[fin], rtol=1e-13, atol=0)


def test_terms_sum_over_absorbers():
    t0 = _term()
    t1 = build_derived_prior(
        absorber=1, i_b_ref=2, i_f_turb=3, ref_mass_amu=1.008, thermal_b_coef=C,
        T_log=True, T_lo=3e3, T_hi=3e4, bNT_log=False, bNT_lo=0.0, bNT_hi=25.0)
    x = np.array([13.0, 0.30, 20.0, 0.10])
    total = float(derived_log_prior((t0, t1), x, np))
    parts = (float(derived_log_prior((t0,), x, np))
             + float(derived_log_prior((t1,), x, np)))
    assert total == pytest.approx(parts, rel=1e-15)


def test_log_family_rejects_nonpositive_lower_bound():
    with pytest.raises(ValueError, match="lo > 0"):
        _term(b_log=True, b_lo=0.0, b_hi=25.0)


# --- T4: the derived box -----------------------------------------------------

def test_derived_box_matches_closed_form_and_encloses():
    from tahr.broadening import physical_to_turbfrac_box
    rng = np.random.default_rng(2)
    for _ in range(40):
        T_lo = 10 ** rng.uniform(2.0, 4.0)
        T_hi = T_lo * 10 ** rng.uniform(0.5, 3.0)
        b_lo = rng.uniform(0.0, 5.0)
        b_hi = b_lo + rng.uniform(1.0, 40.0)
        m = float(rng.choice([1.008, 14.007, 55.845]))
        (bl, bh), (fl, fh) = physical_to_turbfrac_box((T_lo, T_hi), (b_lo, b_hi), m)
        assert bl == pytest.approx(np.sqrt(C**2 * T_lo / m + b_lo**2))
        assert bh == pytest.approx(np.sqrt(C**2 * T_hi / m + b_hi**2))
        # enclosure: every point of the physical rectangle lands inside the box
        T = rng.uniform(T_lo, T_hi, 500)
        bNT = rng.uniform(b_lo, b_hi, 500)
        b2 = C**2 * T / m + bNT**2
        b, f = np.sqrt(b2), bNT**2 / b2
        assert b.min() >= bl - 1e-12 and b.max() <= bh + 1e-12
        assert f.min() >= fl - 1e-12 and f.max() <= fh + 1e-12


def test_f_turb_box_narrows_only_when_b_NT_hi_below_b_ref_lo():
    from tahr.broadening import physical_to_turbfrac_box
    # ordinary case: the f box stays (0, 1) and b_ref does the work
    _, (fl, fh) = physical_to_turbfrac_box((1e3, 1e6), (0.0, 30.0), 1.008)
    assert (fl, fh) == (0.0, 1.0)
    # a high T floor with a low turbulence cap genuinely narrows it
    _, (fl2, fh2) = physical_to_turbfrac_box((1e5, 1e6), (0.0, 3.0), 1.008)
    assert fh2 < 1.0


def test_build_voigt_absorber_accepts_physical_bounds():
    from tahr.bijectors import bounded
    from tahr import build_voigt_absorber

    def mk(**bounds):
        return build_voigt_absorber(
            line_tempnames=["HI_1215", "OI_1355"], z=0.0,
            broadening_spec={"kind": "turb_frac", "b_ref_initial": 15.0,
                             "f_turb_initial": 0.3},
            N_initial={"HI": 1e14, "OI": 1e14}, v_initial=0.0,
            bounds=bounds or None)

    br = mk().broadening
    assert (br.f_turb_lo, br.f_turb_hi) == (0.0, 1.0)        # default path untouched

    br = mk(T=(1e3, 1e6), b_NT=(0.0, 30.0)).broadening
    assert br.b_ref_lo == pytest.approx(4.0616437, abs=1e-6)
    assert br.b_ref_hi == pytest.approx(131.8974967, abs=1e-6)
    b = float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi))
    f = float(bounded(br.f_turb_raw, br.f_turb_lo, br.f_turb_hi))
    assert float(turbfrac_to_T(b, f, br.ref_mass_amu)) == pytest.approx(9.547e3, rel=1e-3)

    # "T" alone stays LEGACY-INERT for turb_frac: one bounds dict is routinely
    # shared across broadening kinds, where "T" belongs to ThermalBroadening.
    br = mk(T=(1e3, 1e6)).broadening
    assert (br.b_ref_lo, br.b_ref_hi) == (0.1, 500.0)

    for kw, match in [({"b_NT": (0.0, 30.0)}, "without 'T'"),
                      ({"T": (1e3, 1e6), "b_NT": (0.0, 30.0), "b_ref": (2.0, 120.0)},
                       "not both"),
                      ({"T": (0.0, 1e6), "b_NT": (0.0, 30.0)}, "both start at 0")]:
        with pytest.raises(ValueError, match=match):
            mk(**kw)


def test_derived_box_tracks_reference_mass():
    """The trap this feature exists to close: the same physical statement must
    give a different b_ref box at a different reference mass."""
    from tahr.broadening import physical_to_turbfrac_box
    (_, h_hi), _ = physical_to_turbfrac_box((1e3, 1e6), (0.0, 30.0), 1.008)
    (_, n_hi), _ = physical_to_turbfrac_box((1e3, 1e6), (0.0, 30.0), 14.007)
    assert h_hi == pytest.approx(131.897, rel=1e-4)
    assert n_hi == pytest.approx(45.686, rel=1e-4)


# --- T1: sample the prior ALONE and check the realised density ---------------
#
# This is the test that actually validates the change of variables: if log|J| is
# wrong the histograms are wrong, and no amount of unit-testing the formula
# catches a wiring error. Thresholds are calibrated, not guessed -- see
# test_prior_only_ks_threshold_has_teeth below.

_KS_MAX = 0.025


def _prior_only_samples(T_prior, b_prior, *, delta_f=0.0, seed=0,
                        n_walkers=64, n_steps=6000, burn=2000):
    """emcee on the prior with NO likelihood, mapped to (T, b_NT).

    ``delta_f`` adds ``delta_f * log(f_turb)`` to the target, which perturbs
    exactly the Jacobian's ``-0.5*log(f)`` term -- used to prove the assertions
    below can fail.
    """
    emcee = pytest.importorskip("emcee")
    from tahr import (AbsorptionPipeline, IdentityLSF, LineWindowSet, Spectrum,
                      build_voigt_absorber)
    from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
    from tahr.mcmc.problem import build_problem

    a = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 15.0, "f_turb_initial": 0.3},
        N_initial={"HI": 1e14}, v_initial=0.0,
        bounds={"T": (1e2, 1e7), "b_NT": (0.0, 60.0)})
    pipe = AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=IdentityLSF())
    w = np.linspace(1210.0, 1222.0, 400)
    spec = Spectrum.from_arrays(w, np.asarray(pipe(w)), 0.01 * np.ones_like(w))
    win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    prob = build_problem(pipe, spec, win,
                         priors=PriorSpec(broadening=BroadeningPrior(T=T_prior, b_NT=b_prior)))
    t = prob.derived_broadening[0]

    @jax.jit
    def target(y):
        x = prob.y_to_x_full(y)
        lp = prob.log_jacobian_from_y(y) + prob.log_prior_from_x(x)
        if delta_f:
            lp = lp + delta_f * jnp.log(jnp.maximum(x[t.i_f_turb], 1e-300))
        return lp

    vec = jax.jit(jax.vmap(target))
    rng = np.random.default_rng(seed)
    p0 = prob.y_init[None, :] + 0.05 * rng.standard_normal((n_walkers, prob.n_params))
    lp = np.asarray(vec(jnp.asarray(p0)))
    for _ in range(20):
        bad = ~np.isfinite(lp)
        if not bad.any():
            break
        p0[bad] = prob.y_init[None, :] + 0.5 * (p0[bad] - prob.y_init[None, :])
        lp = np.asarray(vec(jnp.asarray(p0)))
    sampler = emcee.EnsembleSampler(n_walkers, prob.n_params,
                                    lambda Y: np.asarray(vec(jnp.asarray(Y))),
                                    vectorize=True, moves=emcee.moves.DEMove())
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn, flat=True)
    x = np.asarray(jax.jit(jax.vmap(prob.y_to_x_full))(jnp.asarray(chain)))
    b, f = x[:, t.i_b_ref], x[:, t.i_f_turb]
    return np.asarray(turbfrac_to_T(b, f, t.ref_mass_amu)), np.asarray(turbfrac_to_b_turb(b, f))


def _ks(u):
    """KS distance to Uniform(0,1). We assert on D, not on p: MCMC draws are
    autocorrelated, so the iid p-value is invalid (it reads 0 even for a
    perfectly correct sampler at this sample size)."""
    stats = pytest.importorskip("scipy.stats")
    return stats.kstest(u, "uniform").statistic


def test_prior_only_recovers_loguniform_T_and_uniform_bNT():
    from tahr.mcmc.priors import ParamPrior
    T, B = _prior_only_samples(ParamPrior(scale="log", bounds=(3e3, 3e4)),
                               ParamPrior(scale="linear", bounds=(0.0, 25.0)))
    assert T.min() >= 3e3 and T.max() <= 3e4          # hard support, exactly
    assert B.min() >= 0.0 and B.max() <= 25.0
    assert _ks((np.log(T) - np.log(3e3)) / (np.log(3e4) - np.log(3e3))) < _KS_MAX
    assert _ks(B / 25.0) < _KS_MAX
    assert np.median(T) == pytest.approx(np.sqrt(3e3 * 3e4), rel=0.03)
    assert B.mean() == pytest.approx(12.5, rel=0.03)
    # the requested prior is a product, so the two must come out independent
    assert abs(np.corrcoef(np.log(T), B)[0, 1]) < 0.05


def test_prior_only_recovers_uniform_T_and_loguniform_bNT():
    from tahr.mcmc.priors import ParamPrior
    T, B = _prior_only_samples(ParamPrior(scale="linear", bounds=(3e3, 3e4)),
                               ParamPrior(scale="log", bounds=(1.0, 25.0)), seed=1)
    assert _ks((T - 3e3) / (3e4 - 3e3)) < _KS_MAX
    assert _ks((np.log(B) - np.log(1.0)) / (np.log(25.0) - np.log(1.0))) < _KS_MAX
    assert T.mean() == pytest.approx(16500.0, rel=0.03)
    assert np.median(B) == pytest.approx(5.0, rel=0.05)


@pytest.mark.parametrize("delta_f", [0.5, 0.25])
def test_prior_only_ks_threshold_has_teeth(delta_f):
    """A test that cannot fail is not a test.

    delta_f=+0.5 deletes the Jacobian's -0.5*log(f); +0.25 halves it. Measured
    D: correct 0.005/0.003, halved 0.039/0.101, deleted 0.065/0.166 -- so the
    _KS_MAX threshold sits with ~4x margin below the subtlest error tried.
    """
    from tahr.mcmc.priors import ParamPrior
    T, B = _prior_only_samples(ParamPrior(scale="log", bounds=(3e3, 3e4)),
                               ParamPrior(scale="linear", bounds=(0.0, 25.0)),
                               delta_f=delta_f)
    d_T = _ks((np.log(T) - np.log(3e3)) / (np.log(3e4) - np.log(3e3)))
    d_B = _ks(B / 25.0)
    assert max(d_T, d_B) > _KS_MAX, (
        f"perturbing the Jacobian by {delta_f}*log(f) went undetected "
        f"(D_T={d_T:.4f}, D_B={d_B:.4f}); the threshold is too loose")


# --- T6: init must land inside the support ----------------------------------

def _problem(bounds, prior, b_ref_init=15.0, f_turb_init=0.3):
    from tahr import (AbsorptionPipeline, IdentityLSF, LineWindowSet, Spectrum,
                      build_voigt_absorber)
    from tahr.mcmc.problem import build_problem
    a = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": b_ref_init,
                         "f_turb_initial": f_turb_init},
        N_initial={"HI": 1e14}, v_initial=0.0, bounds=bounds)
    pipe = AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=IdentityLSF())
    w = np.linspace(1210.0, 1222.0, 400)
    spec = Spectrum.from_arrays(w, np.asarray(pipe(w)), 0.01 * np.ones_like(w))
    win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    return build_problem(pipe, spec, win, priors=prior)


def test_x_init_is_projected_into_the_prior_support():
    """A least-squares optimum can sit legally in the (enclosing) sampling box
    yet at zero prior. Every walker seeded from it would then start dead."""
    from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
    prior = PriorSpec(broadening=BroadeningPrior(
        T=ParamPrior(scale="log", bounds=(3e3, 3e4)),
        b_NT=ParamPrior(scale="linear", bounds=(0.0, 25.0))))
    # b_ref=80, f_turb=0.9 -> T=3.9e4 K, b_NT=75.9 km/s: outside on both axes
    prob = _problem({"T": (1e3, 1e6), "b_NT": (0.0, 30.0)}, prior,
                    b_ref_init=80.0, f_turb_init=0.9)
    t = prob.derived_broadening[0]
    b, f = prob.x_init[t.i_b_ref], prob.x_init[t.i_f_turb]
    T, bNT = float(turbfrac_to_T(b, f, t.ref_mass_amu)), float(turbfrac_to_b_turb(b, f))
    assert 3e3 <= T <= 3e4 and 0.0 <= bNT <= 25.0
    assert np.isfinite(float(prob.log_posterior_from_y(prob.y_init)))


def test_out_of_support_beats_the_likelihood():
    """-inf must win over whatever the likelihood returns, so the JAX side
    matches the twin's short-circuit exactly."""
    from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
    prior = PriorSpec(broadening=BroadeningPrior(
        T=ParamPrior(scale="log", bounds=(3e3, 3e4)),
        b_NT=ParamPrior(scale="linear", bounds=(0.0, 25.0))))
    prob = _problem({"T": (1e3, 1e6), "b_NT": (0.0, 30.0)}, prior)
    t = prob.derived_broadening[0]
    y = np.array(prob.y_init)
    y[t.i_f_turb] = 8.0                      # drive f_turb -> 1, so b_NT >> 25
    assert float(prob.log_posterior_from_y(jnp.asarray(y))) == -np.inf


def test_emcee_starts_despite_a_tight_prior_and_large_jitter():
    """The jitter-shrink in EmceeSampler: with a tight rectangle and a big ball,
    a bare init would put many walkers at -inf and abort the run."""
    pytest.importorskip("emcee")
    from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
    from tahr.mcmc.sampler import EmceeSampler
    prior = PriorSpec(broadening=BroadeningPrior(
        T=ParamPrior(scale="log", bounds=(5e3, 1.5e4)),
        b_NT=ParamPrior(scale="linear", bounds=(0.0, 8.0))))
    prob = _problem({"T": (1e3, 1e6), "b_NT": (0.0, 30.0)}, prior)
    res = EmceeSampler().run(prob, n_walkers=32, n_steps=200, burn=50,
                             seed=0, init_jitter=0.8)
    assert res.chain_y.shape[0] == 32 and res.chain_y.shape[1] == 150
    assert res.accept_fraction > 0.05
    # and every retained draw really is inside the stated rectangle
    x = np.asarray(jax.jit(jax.vmap(prob.y_to_x_full))(
        jnp.asarray(res.chain_y.reshape(-1, prob.n_params))))
    t = prob.derived_broadening[0]
    T = np.asarray(turbfrac_to_T(x[:, t.i_b_ref], x[:, t.i_f_turb], t.ref_mass_amu))
    B = np.asarray(turbfrac_to_b_turb(x[:, t.i_b_ref], x[:, t.i_f_turb]))
    assert T.min() >= 5e3 and T.max() <= 1.5e4
    assert B.min() >= 0.0 and B.max() <= 8.0


# --- T5: nested_fit must refuse what its prior transform cannot represent ----

def _nested_inputs():
    from tahr import (AbsorptionPipeline, IdentityLSF, LineWindowSet, Spectrum,
                      build_voigt_absorber)
    a = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 15.0, "f_turb_initial": 0.3},
        N_initial={"HI": 1e14}, v_initial=0.0,
        bounds={"T": (1e3, 1e6), "b_NT": (0.0, 30.0)})
    pipe = AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=IdentityLSF())
    w = np.linspace(1210.0, 1222.0, 400)
    spec = Spectrum.from_arrays(w, np.asarray(pipe(w)), 0.01 * np.ones_like(w))
    win = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    return pipe, spec, win


def test_nested_fit_refuses_a_derived_broadening_prior():
    from tahr.mcmc.nested import nested_fit
    from tahr.mcmc.priors import BroadeningPrior, ParamPrior, PriorSpec
    pipe, spec, win = _nested_inputs()
    prior = PriorSpec(broadening=BroadeningPrior(
        T=ParamPrior(scale="log", bounds=(3e3, 3e4)),
        b_NT=ParamPrior(scale="linear", bounds=(0.0, 25.0))))
    with pytest.raises(NotImplementedError, match="broadening"):
        nested_fit(pipe, spec, win, priors=prior)


def test_nested_fit_refuses_a_scale_override_it_would_have_ignored():
    """Pre-existing silent bug: _prior_transform is a uniform box on the sampling
    axis and never consulted prior_log, so any scale= was quietly dropped."""
    from tahr.mcmc.nested import nested_fit
    from tahr.mcmc.priors import ParamPrior, PriorSpec
    pipe, spec, win = _nested_inputs()
    with pytest.raises(NotImplementedError, match="scale"):
        nested_fit(pipe, spec, win,
                   priors=PriorSpec(by_kind={"N": ParamPrior(scale="linear")}))
