"""End-to-end inference on an analytic photoionization grid with injected truth."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from tahr.cloudy.abundances import CLOUDY_DEFAULT
from tahr.cloudy.grid import IonGrid
from tahr.cloudy.inference import CloudyProblem, fit_cloudy, summarize
from tahr.cloudy.interp import GridInterpolator
from tahr.cloudy.io import load_cloudy_result, save_cloudy_result
from tahr.cloudy.model import CloudModel, Phase
from tahr.cloudy.observations import ComponentObs, Detection, Predicted, SystemObs, UpperLimit

pytest.importorskip("emcee")
pytest.importorskip("arviz")

# Gaussian ion fractions in log U (centre, width, peak) -- a smooth stand-in for PIE physics
_IONS = {
    "HI": (-4.0, 1.2, 0.0), "CII": (-3.6, 0.6, -0.3), "CIII": (-2.8, 0.6, -0.2), "CIV": (-2.0, 0.5, -0.4),
    "SiII": (-3.6, 0.6, -0.4), "SiIII": (-3.0, 0.6, -0.2), "SiIV": (-2.3, 0.5, -0.5), "OVI": (-1.2, 0.5, -0.6),
}


def analytic_grid() -> IonGrid:
    axes = {"z": np.array([0.1]), "logZ": np.arange(-3.0, 1.01, 0.25), "lognH": np.arange(-5.0, -0.99, 0.25),
            "logNHI": np.arange(13.0, 18.01, 0.25)}
    Zg, Mg, Hg, Cg = np.meshgrid(axes["z"], axes["logZ"], axes["lognH"], axes["logNHI"], indexing="ij")
    logU = -1.5 - Hg
    logNH = Cg + 3.0 + 0.8 * (logU + 3.0)  # neutral fraction falls with U
    cols = []
    for ion, (c, w, peak) in _IONS.items():
        logf = peak - 0.5 * ((logU - c) / w) ** 2
        el = "H" if ion == "HI" else ("C" if ion.startswith("C") else ("Si" if ion.startswith("Si") else "O"))
        abund = 0.0 if el == "H" else (CLOUDY_DEFAULT[el] - 12.0 + Mg)
        cols.append(logNH + abund + logf)
    logN = np.stack(cols, axis=-1)
    logN[..., 0] = Cg  # HI is the axis
    extras = {"logT": 4.0 + 0.15 * (logU + 3.0), "logNH_total": logNH, "logU": logU}
    return IonGrid(axes, tuple(_IONS), logN, extras, {"name": "analytic", "z": 0.1})


TRUTH = np.array([-1.0, -3.0, 15.5])


def truth_obs(interp: GridInterpolator) -> SystemObs:
    vals = interp(TRUTH[None, :])[0]
    ions: dict = {}
    for ion, sig in (("HI", 0.05), ("CII", 0.08), ("CIII", 0.08), ("SiII", 0.1), ("SiIII", 0.06), ("SiIV", 0.1)):
        ions[ion] = Detection(float(vals[interp.index_of(ion)]), sig)
    ions["OVI"] = UpperLimit(float(vals[interp.index_of("OVI")]) + 0.5, sigma_dex=0.1)
    ions["CIV"] = Predicted()
    return SystemObs("SYNTH", 0.1, [ComponentObs("c0", ions)])


@pytest.fixture(scope="module")
def setup():
    grid = analytic_grid()
    interp = GridInterpolator(grid, fixed={"z": 0.1})
    obs = truth_obs(interp)
    model = CloudModel(interp, [Phase("c0")], obs=obs)
    return grid, interp, obs, model


def test_problem_transforms_and_start(setup):
    _, _, obs, model = setup
    prob = CloudyProblem(model, obs)
    x = np.array([[-1.0, -3.0, 15.5], [-2.9, -1.1, 17.9]])
    np.testing.assert_allclose(prob.y_to_x(prob.x_to_y(x)), x, atol=1e-9)
    y = np.zeros((1, 3))
    assert prob.log_jacobian_y(y)[0] == pytest.approx(np.sum(np.log(prob.width * 0.25)))
    lp_x = prob.log_posterior_x(TRUTH[None, :])[0]
    assert np.isfinite(lp_x)
    assert prob.log_posterior_y(prob.x_to_y(TRUTH)[None, :])[0] == pytest.approx(lp_x + prob.log_jacobian_y(prob.x_to_y(TRUTH)[None, :])[0])
    assert prob.log_posterior_x(np.array([[-1.0, -6.0, 15.5]]))[0] == -np.inf
    start = prob.find_start(2048, seed=0)
    assert np.all(np.abs(start - TRUTH) < np.array([0.6, 0.4, 0.4]))


def test_fixed_steps_recovers_truth(setup):
    _, _, obs, model = setup
    res = fit_cloudy(model, obs, n_walkers=32, n_steps=1500, seed=1, progress=False)
    assert res.sampler_name == "emcee" and res.n_walkers == 32 and res.n_steps == 1500 and res.burn == 375
    assert res.samples_raw.shape == (32, 1125, 3)
    for i, name in enumerate(res.free_param_names):
        s = res.summary[name]
        assert abs(s["median"] - TRUTH[i]) < 2.5 * max(s["std"], 0.02), name
    assert res.summary["c0_lognH"]["std"] < 0.3
    assert set(res.derived) >= {"c0_logT", "c0_logU", "c0_logNH", "c0_logL_kpc", "c0_logM_msun", "c0_logP_k", "c0_[Si/H]"}
    assert "c0/CIV" in res.predicted and "c0/OVI" in res.predicted
    assert res.predicted["c0/HI"].shape == res.derived["c0_logT"].shape
    assert res.diagnostics["max_rhat"] < 1.2 and res.log_prob.shape == (32, 1125)
    assert res.flat("c0_logZ").size == 32 * 1125 and res.converged is None
    # the upper limit is respected: predicted O VI mostly below the limit
    ovi_lim = obs.component("c0").ions["OVI"].logN
    assert np.mean(res.flat("c0/OVI") < ovi_lim + 0.1) > 0.8
    globals()["_RES"] = res


def test_auto_controller_and_resume(setup):
    from tahr.mcmc.controller import ConvergenceConfig

    _, _, obs, model = setup
    cfg = ConvergenceConfig(window=200, max_steps=1200, ess_target=30.0, rhat_target=1.2, min_windows=2, tau_factor=3.0)
    res = fit_cloudy(model, obs, n_walkers=32, n_steps="auto", convergence=cfg, seed=2, progress=False)
    ctrl = res.diagnostics["controller"]
    assert ctrl is not None and len(ctrl["history"]) >= 2 and res.n_steps <= 1200
    assert res.converged in (True, False)
    again = fit_cloudy(model, obs, n_walkers=32, n_steps=100, burn=0, init_y=res.last_state, seed=3, progress=False)
    assert again.samples_raw.shape == (32, 100, 3)
    with pytest.raises(ValueError):
        fit_cloudy(model, obs, n_walkers=16, n_steps=10, init_y=res.last_state, progress=False)


def test_plot_corner_duck_typing_and_io(tmp_path):
    from tahr.plotting import plot_corner

    res = globals()["_RES"]
    fig = plot_corner(res)
    assert fig is not None
    payload = save_cloudy_result(res, tmp_path, plots=False)
    assert (tmp_path / "cloudy_result.json").is_file() and (tmp_path / "cloudy_samples.npz").is_file()
    assert (tmp_path / "cloudy_report.txt").read_text().startswith("sampler emcee")
    assert payload["summary"]["c0_logZ"]["median"] == pytest.approx(res.summary["c0_logZ"]["median"])
    back = load_cloudy_result(tmp_path)
    assert back.free_param_names == res.free_param_names
    np.testing.assert_array_equal(back.samples_raw, res.samples_raw)
    np.testing.assert_array_equal(back.samples_physical["c0_lognH"], res.samples_physical["c0_lognH"])
    np.testing.assert_array_equal(back.predicted["c0/OVI"], res.predicted["c0/OVI"])
    assert back.summary["c0_logNHI"]["q84"] == pytest.approx(res.summary["c0_logNHI"]["q84"])
    assert summarize(back)["c0_logZ"]["median"] == pytest.approx(res.summary["c0_logZ"]["median"])
