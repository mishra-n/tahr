"""Multilinear grid interpolation: exactness, scipy parity, bounds, LOO errors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from tahr.cloudy.grid import IonGrid
from tahr.cloudy.interp import GridInterpolator, MultilinearInterpolator, leave_one_out_error
from tahr.tests.test_cloudy_grid import synthetic_grid


def _random_points(grid, n, rng, pad=0.0):
    lo = np.array([a[0] for a in grid.axes.values()]) + pad
    hi = np.array([a[-1] for a in grid.axes.values()]) - pad
    return rng.uniform(lo, hi, size=(n, len(lo)))


def test_exact_at_nodes():
    g = synthetic_grid()
    interp = GridInterpolator(g)
    for index in [(0, 0, 0, 0), (1, 2, 3, 2), (0, 1, 2, 1)]:
        theta = np.array([[g.axes[n][i] for n, i in zip(g.axis_names, index)]])
        np.testing.assert_allclose(interp(theta)[0], g.logN[index], atol=1e-12)


def test_linear_species_is_exact_everywhere():
    g = synthetic_grid()
    rng = np.random.default_rng(0)
    theta = _random_points(g, 500, rng)
    interp = GridInterpolator(g, species=("CIV",))
    z, logZ, lognH, logNHI = theta.T
    expected = logNHI + logZ + 0.5 * lognH + 2.0 * z
    np.testing.assert_allclose(interp(theta)[:, 0], expected, atol=1e-10)


def test_parity_with_scipy_on_nonuniform_axes():
    rng = np.random.default_rng(1)
    axes = [np.array([0.0, 0.3, 1.0]), np.array([-2.0, -1.5, -0.25, 0.0, 2.0]), np.array([1.0, 4.0, 4.5, 9.0])]
    values = rng.normal(size=(3, 5, 4, 6))
    ours = MultilinearInterpolator(axes, values)
    ref = RegularGridInterpolator(axes, values, method="linear", bounds_error=False, fill_value=np.nan)
    pts = np.column_stack([rng.uniform(a[0], a[-1], 400) for a in axes])
    got, inside = ours(pts)
    np.testing.assert_allclose(got, ref(pts), atol=1e-12)
    assert inside.all()


def test_outside_is_nan_and_boundary_inclusive():
    g = synthetic_grid()
    interp = GridInterpolator(g)
    edge = np.array([[0.1, -2.0, -4.0, 14.0], [0.2, 0.0, -1.0, 16.0]])
    vals = interp(edge)
    assert np.isfinite(vals).all() and interp.in_bounds(edge).all()
    out = np.array([[0.1, -2.0, -4.5, 15.0], [0.3, -1.0, -3.0, 15.0], [0.1, -1.0, -3.0, 16.5]])
    vals, inside = interp.with_mask(out)
    assert np.isnan(vals).all() and not inside.any()
    mixed = np.vstack([edge, out])
    inside = interp.in_bounds(mixed)
    assert list(inside) == [True, True, False, False, False]


def test_nan_corner_poisons_neighbours_only():
    g = synthetic_grid()
    logN = g.logN.copy()
    logN[0, 1, 1, 1, :] = np.nan  # z=0.1, logZ=-1, lognH=-3, logNHI=15
    g2 = IonGrid(g.axes, g.species, logN, g.extras)
    interp = GridInterpolator(g2, fixed={"z": 0.1})
    near = np.array([[-1.2, -2.8, 15.2]])
    far = np.array([[-0.2, -1.5, 15.5]])
    assert np.isnan(interp(near)).all()
    assert np.isfinite(interp(far)).all()


def test_degenerate_axis_and_species_subset():
    g = synthetic_grid(nz=1)
    interp = GridInterpolator(g, species=("OVI", "HI"))
    assert interp.species == ("OVI", "HI") and interp.axis_names == ("z", "logZ", "lognH", "logNHI")
    theta = np.array([[0.1, -0.5, -2.5, 15.5]])
    vals = interp(theta)[0]
    assert vals[1] == pytest.approx(15.5)
    assert interp.index_of("HI") == 1
    with pytest.raises(KeyError):
        interp.index_of("CIV")
    with pytest.raises(ValueError):
        interp(np.array([[0.1, -0.5, -2.5]]))


def test_fixed_axes_extras_and_evaluate():
    g = synthetic_grid()
    interp = GridInterpolator(g, fixed={"z": 0.15, "logNHI": 15.0})
    assert interp.axis_names == ("logZ", "lognH")
    assert interp.bounds.tolist() == [[-2.0, 0.0], [-4.0, -1.0]]
    theta = np.array([[-1.0, -2.5]])
    ex = interp.extras(theta)
    assert set(ex) == {"logT", "logNH_total"}
    assert ex["logT"][0] == pytest.approx(4.0 + 0.1 * -2.5)
    assert ex["logNH_total"][0] == pytest.approx(15.0 + 3.0 - 0.5 * -2.5)
    d = interp.evaluate(logZ=-1.0, lognH=-2.5)
    assert d["HI"] == pytest.approx(15.0)
    assert d["CIV"] == pytest.approx(15.0 - 1.0 + 0.5 * -2.5 + 2.0 * 0.15)
    with pytest.raises(KeyError):
        interp.evaluate(logZ=-1.0)


def test_leave_one_out_error():
    g = synthetic_grid()
    table = leave_one_out_error(g, "lognH", species=("CIV", "OVI"), min_logN=-100)
    civ = table.set_index("species").loc["CIV"]
    ovi = table.set_index("species").loc["OVI"]
    assert civ["max"] == pytest.approx(0.0, abs=1e-12)
    # OVI = ... - 0.3 lognH^2 with unit spacing: mean of neighbours overshoots by 0.3 everywhere
    assert ovi["median"] == pytest.approx(0.3) and ovi["max"] == pytest.approx(0.3)
    assert ovi["n"] == 2 * 3 * 2 * 3  # 2 interior lognH nodes x other axes
    assert "worst_lognH" in table.columns and ovi["worst_lognH"] in (-3.0, -2.0)
    with pytest.raises(KeyError):
        leave_one_out_error(g, "logT")
    with pytest.raises(ValueError):
        leave_one_out_error(g, "z")  # only 2 nodes
