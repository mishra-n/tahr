"""Smoke tests for every Cloudy plotting function (Agg backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from tahr.cloudy import plots
from tahr.cloudy.inference import fit_cloudy
from tahr.cloudy.interp import GridInterpolator
from tahr.cloudy.model import CloudModel, Phase
from tahr.cloudy.observations import ComponentObs, Detection, Range, SystemObs, UpperLimit
from tahr.tests.test_cloudy_inference import TRUTH, analytic_grid, truth_obs

pytest.importorskip("emcee")
pytest.importorskip("corner")


@pytest.fixture(scope="module")
def setup():
    grid = analytic_grid()
    interp = GridInterpolator(grid, fixed={"z": 0.1})
    obs = truth_obs(interp)
    model = CloudModel(interp, [Phase("c0")], obs=obs)
    res = fit_cloudy(model, obs, n_walkers=24, n_steps=400, seed=5, progress=False)
    return grid, interp, obs, model, res


def test_labels():
    assert plots.ion_label("CIV") == "C IV" and plots.ion_label("HI") == "H I"
    assert "n_" in plots.axis_label("lognH") and plots.axis_label("c0_logL_kpc").startswith("c0:")
    assert plots.axis_label("c0_[C/Si]") == "c0: [C/Si]" and plots.axis_label("weird") == "weird"


def test_grid_map_and_panels(setup, tmp_path):
    grid, _, obs, _, _ = setup
    fig = plots.plot_grid_map(grid, fixed={"logNHI": 15.5}, shade="OVI", obs=obs, component="c0",
                              length_contours=(0.0, 1.0), length_hatch_kpc=100.0,
                              save_path=[str(tmp_path / "map.png"), str(tmp_path / "map.pdf")])
    assert (tmp_path / "map.png").is_file() and (tmp_path / "map.pdf").is_file()
    plt.close(fig)
    fig = plots.plot_grid_map(grid, fixed={"logNHI": 15.5}, contours={"CIV": [13.0, 13.5], "OVI": 13.0}, offsets={"C": 0.3})
    plt.close(fig)
    fig = plots.plot_grid_map_panels(grid, cols=("logNHI", [14.0, 16.0]), rows=("offset:C", [-0.5, 0.5]),
                                     shade="CIV", obs=obs, component="c0", save_path=str(tmp_path / "panels.png"))
    assert (tmp_path / "panels.png").is_file()
    plt.close(fig)
    with pytest.raises(ValueError):
        plots.plot_grid_map(grid)  # logNHI not fixed


def test_ion_curves_and_ratio_map(setup, tmp_path):
    grid, _, obs, _, _ = setup
    fig = plots.plot_ion_curves(grid, fixed={"logZ": -1.0, "logNHI": 15.5}, species=("HI", "CIII", "CIV", "OVI"), obs=obs, component="c0",
                                save_path=str(tmp_path / "curves.png"))
    plt.close(fig)
    fig = plots.plot_ion_curves(grid, fixed={"logZ": -1.0, "logNHI": 15.5}, species=("CII", "CIII", "CIV"), quantity="fion")
    plt.close(fig)
    with pytest.raises(ValueError):
        plots.plot_fion_vs_T(grid, ("HI",), fixed={"logZ": -1.0, "logNHI": 15.5})
    fig = plots.plot_ratio_map(grid, "SiIV", "OVI", fixed={"logNHI": 15.5}, obs_ratio=(-0.5, "upper", 0.1), levels=(-1.0, 0.0, 1.0),
                               save_path=str(tmp_path / "ratio.png"))
    plt.close(fig)
    fig = plots.plot_ratio_map(grid, "CIII", "CIV", fixed={"logNHI": 15.5}, obs_ratio=(0.3, "det", 0.2))
    plt.close(fig)


def test_exclusion_map(setup, tmp_path):
    _, _, obs, model, _ = setup
    fig = plots.plot_exclusion_map(model, obs, x="c0_lognH", y="c0_logZ", fixed={"c0_logNHI": 15.5}, n_fine=40,
                                   save_path=str(tmp_path / "excl.png"))
    assert (tmp_path / "excl.png").is_file()
    plt.close(fig)


def test_inference_figures(setup, tmp_path):
    _, _, obs, _, res = setup
    fig = plots.plot_ion_ladder(res, obs, n_draws=30, save_path=str(tmp_path / "ladder.png"))
    plt.close(fig)
    fig = plots.plot_ion_ladder(res, None, n_draws=0, show_sum=True)  # observed summaries from obs_spec
    plt.close(fig)
    fig = plots.plot_cloudy_corner(res, save_path=str(tmp_path / "corner.png"))
    plt.close(fig)
    fig = plots.plot_cloudy_corner(res, params=("c0_lognH",), derived=("logU",))
    plt.close(fig)
    fig = plots.plot_posterior_predictive(res, obs, save_path=str(tmp_path / "ppc.png"))
    plt.close(fig)
    obs2 = SystemObs("S", 0.1, [ComponentObs("c0", {"HI": Detection(15.5, 0.1)}, extra={"logT": np.random.default_rng(0).normal(4.2, 0.1, 500)})])
    fig = plots.plot_temperature_check(res, obs2, save_path=str(tmp_path / "temp.png"))
    plt.close(fig)
    written = plots.save_standard_figures(res, tmp_path / "std", prefix="test", formats=("png",), obs=obs)
    assert len(written) == 3 and all((tmp_path / "std" / f"test_{n}.png").is_file() for n in ("ladder", "corner", "ppc"))


def test_sample_summary(tmp_path):
    table = pd.DataFrame({
        "name": ["a", "b", "c"], "d_over_Rvir": [0.2, 0.5, 0.9],
        "logZ_median": [-1.0, -0.5, -2.0], "logZ_q16": [-1.2, -0.7, -3.0], "logZ_q84": [-0.8, -0.3, -1.0],
        "logZ_q95": [-0.7, -0.2, -0.8], "logZ_constrained": [True, True, False],
    })
    fig = plots.plot_sample_summary(table, save_path=str(tmp_path / "sample.png"), annotate=True)
    assert (tmp_path / "sample.png").is_file()
    plt.close(fig)


def test_two_component_ladder(tmp_path):
    grid = analytic_grid()
    interp = GridInterpolator(grid, fixed={"z": 0.1})
    obs = SystemObs("S2", 0.1, [ComponentObs("cool", {"HI": Detection(15.5, 0.1), "SiIII": Detection(13.0, 0.1), "OVI": UpperLimit(13.0)}),
                                ComponentObs("warm", {"HI": Detection(14.0, 0.2), "OVI": Detection(14.0, 0.1)})])
    model = CloudModel(interp, [Phase("cool"), Phase("warm")], obs=obs)
    res = fit_cloudy(model, obs, n_walkers=24, n_steps=200, seed=7, progress=False)
    fig = plots.plot_ion_ladder(res, obs, n_draws=10, show_sum=True, save_path=str(tmp_path / "ladder2.png"))
    plt.close(fig)
    fig = plots.plot_cloudy_corner(res, derived=("logL_kpc", "total"))
    plt.close(fig)


def test_range_observations_draw(tmp_path):
    grid = analytic_grid()
    interp = GridInterpolator(grid, fixed={"z": 0.1})
    obs = truth_obs(interp)
    civ = float(interp(TRUTH[None, :])[0][interp.index_of("CIV")])
    obs.components[0].ions["HI"] = Range(14.5, 17.5)  # a saturated H I: flat between its limits
    obs.components[0].ions["CIV"] = Range(civ - 0.3, civ + 0.3)
    model = CloudModel(interp, [Phase("c0")], obs=obs)
    res = fit_cloudy(model, obs, n_walkers=24, n_steps=200, seed=3, progress=False)
    assert res.obs_spec["components"][0]["ions"]["HI"]["kind"] == "range"
    fig = plots.plot_ion_ladder(res, obs, n_draws=10, save_path=str(tmp_path / "ladder_range.png"))
    assert "flat ranges" in fig.axes[0].get_title()
    plt.close(fig)
    fig = plots.plot_ion_ladder(res, None, n_draws=0)  # the serialized box from obs_spec
    plt.close(fig)
    fig = plots.plot_posterior_predictive(res, obs, save_path=str(tmp_path / "ppc_range.png"))
    plt.close(fig)
    fig = plots.plot_grid_map(grid, fixed={"logNHI": 15.5}, shade="OVI", obs=obs, component="c0")
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "C IV (flat range)" in labels
    plt.close(fig)
    fig = plots.plot_ion_curves(grid, fixed={"logZ": -1.0, "logNHI": 15.5}, species=("HI", "CIII", "CIV"), obs=obs, component="c0",
                                save_path=str(tmp_path / "curves_range.png"))
    plt.close(fig)
    assert all((tmp_path / f).is_file() for f in ("ladder_range.png", "ppc_range.png", "curves_range.png"))
