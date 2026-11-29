"""Resumable chains: final_y / init_y_names in mcmc_fit, convergence_prefix, judge_merged."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

emcee = pytest.importorskip("emcee")
pytest.importorskip("arviz")

from tahr import (AbsorptionPipeline, IdentityLSF, LineWindowSet, Spectrum,  # noqa: E402
                  build_voigt_absorber, least_squares_fit, mcmc_fit)

_B = {"N_HI": (1e12, 1e18), "v": (-200.0, 200.0), "T": (1e3, 1e6), "b_other": (1.0, 80.0)}


def _problem():
    rng = np.random.default_rng(3)
    wave = np.linspace(1210, 1220, 700)

    def mk(logN, v, T, b):
        return build_voigt_absorber(line_tempnames=["HI_1215"], z=0.0,
                                    broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b},
                                    N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_B)

    truth = AbsorptionPipeline(absorbers=(mk(14.4, -10.0, 1.5e4, 10.0),), continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0, sigma), sigma)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-400.0, vmax=400.0)
    init = AbsorptionPipeline(absorbers=(mk(14.0, 0.0, 1e4, 12.0),), continuum=None, lsf=IdentityLSF())
    res = least_squares_fit(init, spec, windows, max_steps=200)
    return res.pipeline, spec, windows


@pytest.fixture(scope="module")
def first_segment():
    pipe, spec, windows = _problem()
    mc = mcmc_fit(pipe, spec, windows, n_walkers=16, n_steps=150, burn=50, seed=1, backend="jax",
                  progress=False)
    return pipe, spec, windows, mc


def test_final_y_is_the_last_ensemble_state_and_warm_starts(first_segment):
    pipe, spec, windows, mc = first_segment
    assert mc.final_y is not None and mc.final_y.shape == (16, len(mc.free_param_names))
    mc2 = mcmc_fit(pipe, spec, windows, n_walkers=16, n_steps=100, burn=0, seed=2, backend="jax",
                   progress=False, init_y=mc.final_y, init_y_names=mc.free_param_names)
    # a warm start begins on the posterior: no burn needed, the medians agree
    for name in mc.free_param_names:
        a = np.median(mc.samples_physical[name])
        b = np.median(mc2.samples_physical[name])
        s = np.std(mc.samples_physical[name])
        assert abs(a - b) < 3 * s + 1e-6, name


def test_init_y_names_mismatch_refuses(first_segment):
    pipe, spec, windows, mc = first_segment
    with pytest.raises(ValueError, match="different parameters"):
        mcmc_fit(pipe, spec, windows, n_walkers=16, n_steps=10, burn=0, backend="jax", progress=False,
                 init_y=mc.final_y, init_y_names=tuple(reversed(mc.free_param_names)))


def test_resume_stops_on_merged_convergence(first_segment):
    """A continuation judged on prefix + itself stops after ONE window once the merged chain
    passes (the segment alone could not: the controller needs min_windows=2 by itself)."""
    from tahr import ConvergenceConfig

    pipe, spec, windows, mc = first_segment
    # a long, well-mixed prefix: three copies of segment 1 (the rule only sees the samples)
    prefix = {n: np.concatenate([mc.samples_physical[n]] * 3, axis=1) for n in mc.free_param_names}
    cc = ConvergenceConfig(window=100, max_steps=1000, rhat_target=3.0, ess_target=10.0, tau_factor=2.0)
    mc2 = mcmc_fit(pipe, spec, windows, n_walkers=16, n_steps="auto", seed=4, backend="jax",
                   progress=False, init_y=mc.final_y, init_y_names=mc.free_param_names,
                   convergence=cc, convergence_prefix=prefix)
    ctrl = mc2.diagnostics["controller"]
    assert ctrl["stop_reason"] == "converged_merged" and ctrl["converged"]
    assert len(ctrl["history"]) == 1 and ctrl["history"][0]["merged"]["converged"]
    assert ctrl["history"][0]["merged"]["stored_steps"] > prefix[mc.free_param_names[0]].shape[1]

    with pytest.raises(ValueError, match="different parameters"):
        mcmc_fit(pipe, spec, windows, n_walkers=16, n_steps="auto", backend="jax", progress=False,
                 init_y=mc.final_y, init_y_names=mc.free_param_names, convergence=cc,
                 convergence_prefix={"other": prefix[mc.free_param_names[0]]})


def test_judge_merged_matches_controller_criteria():
    from tahr import ConvergenceConfig
    from tahr.mcmc.controller import judge_merged
    from tahr.mcmc.diagnostics import compute_diagnostics

    rng = np.random.default_rng(0)
    good = {"a": rng.normal(size=(16, 4000)), "b": rng.normal(size=(16, 4000))}
    diag = lambda sn: compute_diagnostics(sn, accept_prob=0.3, num_warmup=0, prior_spec=None)  # noqa: E731
    assert judge_merged(good, ConvergenceConfig(), diag)["converged"]
    bad = dict(good, b=good["b"] + np.arange(16)[:, None])          # walkers stuck apart
    j = judge_merged(bad, ConvergenceConfig(), diag)
    assert not j["converged"] and j["gate_rhat"] > 1.01
    # rhat_params gates only the named parameters
    assert judge_merged(bad, ConvergenceConfig(rhat_params=("a",)), diag)["gate_rhat"] < 1.01
