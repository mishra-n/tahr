"""Smoke + correctness tests for the emcee MCMC layer (small runs for speed)."""

from __future__ import annotations

import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import jax.numpy as jnp
import numpy as np
import pytest

emcee = pytest.importorskip("emcee")
arviz = pytest.importorskip("arviz")
corner = pytest.importorskip("corner")

from tahr import (
    AbsorptionPipeline,
    ColumnOrder,
    IdentityLSF,
    LineWindow,
    LineWindowSet,
    ParamPrior,
    PriorSpec,
    Spectrum,
    VelocityOrder,
    build_voigt_absorber,
    least_squares_fit,
    mcmc_fit,
    physical_samples_summary,
    plot_corner,
    plot_mcmc_diagnostics,
    plot_nuts_diagnostics,
)

_HI_BOUNDS = {"N_HI": (1e12, 1e18), "v": (-200., 200.), "T": (1e3, 1e6), "b_other": (1., 80.)}


def _mk(z, logN, v, T, b):
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=z,
        broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b},
        N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_HI_BOUNDS,
    )


def _one_absorber(seed=11):
    rng = np.random.default_rng(seed)
    wave = np.linspace(1210, 1220, 800)
    truth = AbsorptionPipeline(absorbers=(_mk(0., np.log10(3e14), -15., 1.5e4, 10.),),
                               continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    init = AbsorptionPipeline(absorbers=(_mk(0., 14.0, 0., 1e4, 12.),), continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400., vmax=400.)
    return init, spectrum, windows


def _two_absorbers(v0, v1, logN0, logN1, seed=7):
    rng = np.random.default_rng(seed)
    wave = np.linspace(1208, 1224, 900)
    truth = AbsorptionPipeline(
        absorbers=(_mk(0., logN0, v0, 2e4, 12.), _mk(0., logN1, v1, 2e4, 12.)),
        continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    init = AbsorptionPipeline(
        absorbers=(_mk(0., 14.0, v0 - 5, 2.5e4, 13.), _mk(0., 14.0, v1 + 5, 2.5e4, 13.)),
        continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet(windows=(LineWindow("HI_1215", 0.0, ((-400., 400.),), "a"),))
    return init, spectrum, windows


def test_mcmc_fit_returns_expected_structure():
    pipeline, spectrum, windows = _one_absorber()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    mc = mcmc_fit(res.pipeline, spectrum, windows, n_walkers=16, n_steps=200, burn=50,
                  seed=0, progress=False)
    assert mc.samples_raw.shape == (16, 150, 4)
    assert set(mc.free_param_names) == {"absorber_0_N_HI", "absorber_0_v",
                                        "absorber_0_T", "absorber_0_b_other"}
    for name in mc.free_param_names:
        assert mc.samples_physical[name].shape == (16, 150)
        assert mc.samples_raw_named[name].shape == (16, 150)
    for key in ("r_hat", "ess_bulk", "ess_tail", "accept_prob", "num_warmup", "prior_spec"):
        assert key in mc.diagnostics
    assert 0.0 <= mc.diagnostics["accept_prob"] <= 1.0
    assert all(np.isfinite(v) for v in mc.diagnostics["r_hat"].values())
    summ = physical_samples_summary(mc)
    assert set(summ["absorber_0_v"]) >= {"median", "q16", "q84", "mean", "std", "is_log"}


def test_moves_option_resolution_and_runs():
    from tahr.mcmc.sampler import _resolve_moves

    # string resolution: stretch/None -> emcee default; "de" -> DEMove + StretchMove
    assert _resolve_moves("stretch") is None
    assert _resolve_moves(None) is None
    de = _resolve_moves("de")
    assert [(type(m), w) for m, w in de] == [(emcee.moves.DEMove, 0.8),
                                             (emcee.moves.StretchMove, 0.2)]
    old = _resolve_moves("de-snooker316")
    assert [(type(m), w) for m, w in old] == [(emcee.moves.DEMove, 0.8),
                                              (emcee.moves.DESnookerMove, 0.2)]
    # a raw emcee moves spec passes through unchanged
    custom = [(emcee.moves.StretchMove(), 1.0)]
    assert _resolve_moves(custom) is custom

    pipeline, spectrum, windows = _one_absorber()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    for mv in ("de", "stretch", None):
        mc = mcmc_fit(res.pipeline, spectrum, windows, n_walkers=16, n_steps=120,
                      burn=40, seed=0, moves=mv, progress=False)
        assert mc.samples_raw.shape == (16, 80, 4)
        assert all(np.isfinite(v) for v in mc.diagnostics["r_hat"].values())


def test_mcmc_posterior_brackets_v_truth():
    pipeline, spectrum, windows = _one_absorber()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    mc = mcmc_fit(res.pipeline, spectrum, windows, n_walkers=24, n_steps=400, burn=100,
                  seed=1, progress=False)
    v = mc.samples_physical["absorber_0_v"].reshape(-1)
    q16, q84 = np.quantile(v, [0.16, 0.84])
    assert q16 <= -15.0 <= q84


def test_velocity_ordering_enforced():
    pipeline, spectrum, windows = _two_absorbers(-30., 30., 14.3, 14.0)
    mc = mcmc_fit(pipeline, spectrum, windows, ordering=[VelocityOrder([0, 1])],
                  n_walkers=24, n_steps=300, burn=80, seed=0, progress=False)
    v0 = mc.samples_physical["absorber_0_v"].reshape(-1)
    v1 = mc.samples_physical["absorber_1_v"].reshape(-1)
    assert np.all(v0 < v1)


def test_velocity_ordering_specific_subset():
    # 3 absorbers, order only components [0, 2]; component 1 unconstrained
    rng = np.random.default_rng(3)
    wave = np.linspace(1206, 1226, 1000)
    truth = AbsorptionPipeline(
        absorbers=(_mk(0., 14.2, -60., 2e4, 12.), _mk(0., 14.0, 0., 2e4, 12.),
                   _mk(0., 14.1, 60., 2e4, 12.)), continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    init = AbsorptionPipeline(
        absorbers=(_mk(0., 14.0, -55., 2.5e4, 13.), _mk(0., 14.0, 5., 2.5e4, 13.),
                   _mk(0., 14.0, 55., 2.5e4, 13.)), continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet(windows=(LineWindow("HI_1215", 0.0, ((-400., 400.),), "a"),))
    mc = mcmc_fit(init, spectrum, windows, ordering=[VelocityOrder([0, 2])],
                  n_walkers=28, n_steps=300, burn=80, seed=0, progress=False)
    v0 = mc.samples_physical["absorber_0_v"].reshape(-1)
    v2 = mc.samples_physical["absorber_2_v"].reshape(-1)
    assert np.all(v0 < v2)


def test_auto_ordering_default_orders_components():
    # ordering defaults to "auto": two same-(z, v-bounds) free-v absorbers get a
    # VelocityOrder without the caller asking for one.
    pipeline, spectrum, windows = _two_absorbers(-30., 30., 14.3, 14.0)
    mc = mcmc_fit(pipeline, spectrum, windows,
                  n_walkers=24, n_steps=300, burn=80, seed=0, progress=False)
    assert len(mc.ordered_groups) == 1
    v0 = mc.samples_physical["absorber_0_v"].reshape(-1)
    v1 = mc.samples_physical["absorber_1_v"].reshape(-1)
    assert np.all(v0 < v1)


def test_auto_ordering_escape_hatch_none():
    pipeline, spectrum, windows = _two_absorbers(-30., 30., 14.3, 14.0)
    mc = mcmc_fit(pipeline, spectrum, windows, ordering=None,
                  n_walkers=16, n_steps=120, burn=40, seed=0, progress=False)
    assert mc.ordered_groups == ()


def test_auto_velocity_ordering_grouping_rules():
    from tahr import IdentityLSF as _ILSF
    from tahr.mcmc.api import _auto_velocity_ordering

    a0, a1 = _mk(0., 14.0, -30., 2e4, 12.), _mk(0., 14.0, 30., 2e4, 12.)
    p = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=_ILSF())
    assert _auto_velocity_ordering(p) == [VelocityOrder((0, 1))]

    # different z -> physically unrelated -> not grouped
    p2 = AbsorptionPipeline(absorbers=(a0, _mk(0.001, 14.0, 30., 2e4, 12.)),
                            continuum=None, lsf=_ILSF())
    assert _auto_velocity_ordering(p2) is None

    # frozen v is excluded
    frozen = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.,
        broadening_spec={"kind": "thermal", "T_initial": 2e4, "b_other_initial": 12.},
        N_initial={"HI": 1e14}, bounds=_HI_BOUNDS, freeze=("v",))
    p3 = AbsorptionPipeline(absorbers=(a0, frozen), continuum=None, lsf=_ILSF())
    assert _auto_velocity_ordering(p3) is None


def test_column_ordering_enforced():
    pipeline, spectrum, windows = _two_absorbers(-8., 8., 14.0, 14.4)
    mc = mcmc_fit(pipeline, spectrum, windows, ordering=[ColumnOrder("HI", [0, 1])],
                  n_walkers=24, n_steps=300, burn=80, seed=0, progress=False)
    lN0 = mc.samples_physical["absorber_0_N_HI"].reshape(-1)  # log10(N)
    lN1 = mc.samples_physical["absorber_1_N_HI"].reshape(-1)
    assert np.all(lN0 < lN1)


def _one_absorber_identified(seed=19):
    """Single HI_1215 absorber with T frozen: every sampled param is data-identified
    (the free single-ion T is a non-identifiable ridge — wrong for controller
    tests, which need a problem that genuinely converges)."""
    rng = np.random.default_rng(seed)
    wave = np.linspace(1210, 1220, 800)

    def mk(logN, v, b):
        return build_voigt_absorber(
            line_tempnames=["HI_1215"], z=0.,
            broadening_spec={"kind": "thermal", "T_initial": 1.5e4, "b_other_initial": b},
            N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_HI_BOUNDS,
            freeze=("T",))

    truth = AbsorptionPipeline(absorbers=(mk(np.log10(3e14), -15., 10.),),
                               continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    init = AbsorptionPipeline(absorbers=(mk(14.0, -10., 12.),), continuum=None,
                              lsf=IdentityLSF())
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400., vmax=400.)
    return init, spectrum, windows


def test_controller_early_stops_on_easy_problem():
    from tahr import ConvergenceConfig

    pipeline, spectrum, windows = _one_absorber_identified()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    cfg = ConvergenceConfig(window=300, rhat_target=1.02, ess_target=200.0,
                            tau_factor=40.0, max_steps=20000)
    mc = mcmc_fit(res.pipeline, spectrum, windows, n_walkers=24, n_steps="auto",
                  convergence=cfg, seed=0, progress=False)
    ctrl = mc.diagnostics["controller"]
    assert ctrl["converged"] is True
    assert ctrl["true_steps"] < cfg.max_steps          # stopped well under budget
    assert mc.n_steps == ctrl["true_steps"]
    assert mc.burn == ctrl["burn_stored"] * ctrl["thin"]
    assert len(ctrl["history"]) >= cfg.min_windows
    assert mc.diagnostics["max_rhat"] <= 1.1


def test_controller_reports_honest_nonconvergence():
    from tahr import ConvergenceConfig

    pipeline, spectrum, windows = _one_absorber_identified()
    cfg = ConvergenceConfig(window=100, rhat_target=1.0005, ess_target=1e6,
                            max_steps=300)
    mc = mcmc_fit(pipeline, spectrum, windows, n_walkers=16, n_steps="auto",
                  convergence=cfg, seed=0, progress=False)
    ctrl = mc.diagnostics["controller"]
    assert ctrl["converged"] is False                  # honest at budget
    assert ctrl["true_steps"] == cfg.max_steps


def test_controller_auto_thin_math():
    from tahr.mcmc.controller import ConvergenceConfig, _auto_thin

    # generous budget -> no thinning
    assert _auto_thin(ConvergenceConfig(), n_walkers=46, n_params=22) == 1
    # 400 walkers x 200 params x 50k steps ~ 19 GB raw -> must thin under 4 GB
    thin = _auto_thin(ConvergenceConfig(memory_budget_gb=4.0), 400, 200)
    stored = 50_000 / thin
    assert thin > 1 and 3.0 * 400 * 201 * 8 * stored <= 4.0e9 * 1.01
    # explicit thin respected
    assert _auto_thin(ConvergenceConfig(thin_by=7), 46, 22) == 7


def test_prior_bounds_override():
    pipeline, spectrum, windows = _one_absorber()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    mc = mcmc_fit(res.pipeline, spectrum, windows,
                  priors=PriorSpec(by_name={"absorber_0_v": ParamPrior(bounds=(-50., 50.))}),
                  n_walkers=16, n_steps=200, burn=50, seed=0, progress=False)
    v = mc.samples_physical["absorber_0_v"].reshape(-1)
    assert v.min() >= -50.0 and v.max() <= 50.0


def test_plot_corner_and_diagnostics_save_files():
    pipeline, spectrum, windows = _one_absorber()
    res = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    mc = mcmc_fit(res.pipeline, spectrum, windows, n_walkers=16, n_steps=200, burn=50,
                  seed=0, progress=False)
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "corner.png")
        p2 = os.path.join(d, "diag.png")
        plot_corner(mc, save_path=p1)
        fig = plot_mcmc_diagnostics(mc, save_path=p2)
        assert os.path.getsize(p1) > 1000
        assert os.path.getsize(p2) > 1000
    assert fig._suptitle.get_text() == "MCMC diagnostics"
    with pytest.warns(DeprecationWarning, match="plot_mcmc_diagnostics"):
        fig_old = plot_nuts_diagnostics(mc)
    assert fig_old._suptitle.get_text() == "MCMC diagnostics"


def test_controller_wall_budget_stops_cleanly_and_returns_chain():
    """A wall-clock budget must end the run CLEANLY (chain returned, reason
    recorded) — an unattended long run relies on this instead of an external
    `timeout`, which would kill the process and lose every sample."""
    from tahr import ConvergenceConfig

    pipeline, spectrum, windows = _one_absorber_identified()
    cfg = ConvergenceConfig(window=100, rhat_target=1.0, ess_target=1e9,
                            max_steps=100_000, max_wall_s=5.0)
    mc = mcmc_fit(pipeline, spectrum, windows, n_walkers=16, n_steps="auto",
                  convergence=cfg, seed=0, progress=False)
    ctrl = mc.diagnostics["controller"]
    assert ctrl["stop_reason"] == "wall_budget"
    assert ctrl["converged"] is False           # honest: budget, not convergence
    assert ctrl["true_steps"] < 100_000         # stopped early
    assert ctrl["wall_s"] >= 5.0
    n = len(mc.free_param_names)
    for arr in mc.samples_physical.values():    # a usable chain came back
        assert arr.size > 0 and np.all(np.isfinite(arr))
    assert n > 0
