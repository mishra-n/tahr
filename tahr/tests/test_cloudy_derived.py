"""n_H <-> U conversions from a grid's own logU extra, and logU prior boxes in build_model."""

from __future__ import annotations

import numpy as np
import pytest

from tahr.cloudy.derived import log_phi_over_c, lognH_from_logU, logU_from_lognH
from tahr.cloudy.grid import IonGrid
from tahr.tests.test_cloudy_inference import analytic_grid


def _two_z_grid(phi_nodes=(-6.0, -5.0)) -> IonGrid:
    """A grid whose logU = log(phi/c)(z) - lognH, with a known phi at z = 0.1 and 0.5."""
    axes = {"z": np.array([0.1, 0.5]), "logZ": np.array([-1.0, 0.0]), "lognH": np.arange(-5.0, -1.9, 0.5),
            "logNHI": np.array([14.0, 15.0, 16.0])}
    Zg, _, Hg, _ = np.meshgrid(*axes.values(), indexing="ij")
    logU = np.where(Zg < 0.3, phi_nodes[0], phi_nodes[1]) - Hg
    logN = np.zeros(logU.shape + (1,))
    return IonGrid(axes, ("HI",), logN, {"logU": logU}, {"name": "twoz"})


def test_phi_exact_at_nodes_and_linear_between():
    g = _two_z_grid()
    assert np.allclose(log_phi_over_c(g, [0.1, 0.5]), [-6.0, -5.0])
    assert np.isclose(log_phi_over_c(g, 0.3), -5.5)
    with pytest.raises(ValueError):
        log_phi_over_c(g, 0.9)


def test_round_trip_and_select_z_agreement():
    g = _two_z_grid()
    nh = np.array([-4.5, -3.0, -2.2])
    for z in (0.1, 0.23, 0.5):
        u = logU_from_lognH(nh, z, g)
        assert np.allclose(lognH_from_logU(u, z, g), nh)
        # agrees with the grid's own logU interpolated at z (what a Cloudy posterior derives)
        gz = g.select_z(z)
        assert np.allclose(gz.extras["logU"][0, :, 0] + gz.axes["lognH"], log_phi_over_c(g, z))


def test_single_z_grid_uses_meta():
    g = analytic_grid()           # logU = -1.5 - lognH at z = 0.1
    assert np.isclose(log_phi_over_c(g, 0.1), -1.5)
    assert np.isclose(logU_from_lognH(-3.0, 0.1, g), 1.5)
    with pytest.raises(ValueError):
        log_phi_over_c(g, 0.3)


def test_inconsistent_logU_is_refused():
    g = _two_z_grid()
    g.extras["logU"] = g.extras["logU"] + 0.1 * g._broadcast_axis("logNHI")
    with pytest.raises(ValueError, match="not phi"):
        log_phi_over_c(g, 0.1)


def test_logU_gaussian_prior_in_model():
    from tahr.cloudy.interp import GridInterpolator
    from tahr.cloudy.model import CloudModel, Phase

    g = analytic_grid()           # log(phi/c) = -1.5
    interp = GridInterpolator(g, fixed={"z": 0.1})
    plain = CloudModel(interp, [Phase("c0")])
    model = CloudModel(interp, [Phase("c0", logU_gaussian=(1.2, 0.3))])
    theta = np.array([[-1.0, -3.0, 15.0], [-1.0, -2.4, 15.0]])   # log U = 1.5 and 0.9
    d = model.log_prior(theta) - plain.log_prior(theta)
    assert np.allclose(d, [-0.5 * (0.3 / 0.3) ** 2, -0.5 * (-0.3 / 0.3) ** 2])
    assert "Normal" in model.prior_spec()["c0_lognH"]
    assert model.to_dict()["phases"][0]["logU_gaussian"] == [1.2, 0.3]
    with pytest.raises(ValueError):
        Phase("c1", free=("logZ", "logNHI"), fixed={"lognH": -3.0}, logU_gaussian=(1.0, 0.3))
    # prior-only sampling: log U recovers N(mu, sigma) well inside the lognH box (-5, -1 -> U in [-0.5, 3.5])
    rng = np.random.default_rng(0)
    nh = rng.uniform(-5.0, -1.0, 200000)
    th = np.column_stack([np.full_like(nh, -1.0), nh, np.full_like(nh, 15.0)])
    w = np.exp(model.log_prior(th) - plain.log_prior(th))
    u = -1.5 - nh
    m = np.average(u, weights=w)
    sd = np.sqrt(np.average((u - m) ** 2, weights=w))
    assert abs(m - 1.2) < 0.01 and abs(sd - 0.3) < 0.01
