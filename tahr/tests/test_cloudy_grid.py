"""IonGrid container: validation, IO, slicing, redshift selection, full_grid.dat loader."""

from __future__ import annotations

import numpy as np
import pytest

from tahr.cloudy.abundances import SolarAbundances
from tahr.cloudy.grid import IonGrid


def synthetic_grid(nz=2):
    axes = {
        "z": np.linspace(0.1, 0.1 + 0.1 * (nz - 1), nz),
        "logZ": np.array([-2.0, -1.0, 0.0]),
        "lognH": np.array([-4.0, -3.0, -2.0, -1.0]),
        "logNHI": np.array([14.0, 15.0, 16.0]),
    }
    Zg, Ng, Hg, Cg = np.meshgrid(axes["z"], axes["logZ"], axes["lognH"], axes["logNHI"], indexing="ij")
    logN = np.stack(
        [
            Cg,  # HI = the axis
            Cg + Ng + 0.5 * Hg + 2.0 * Zg,  # CIV: linear in everything
            Cg + Ng - 0.3 * Hg**2,  # OVI: curved in lognH
        ],
        axis=-1,
    )
    extras = {"logT": 4.0 + 0.1 * Hg, "logNH_total": Cg + 3.0 - 0.5 * Hg, "ok": np.ones(Cg.shape, bool)}
    return IonGrid(axes, ("HI", "CIV", "OVI"), logN, extras, {"solar": SolarAbundances.cloudy_default().to_dict()})


def test_basic_properties():
    g = synthetic_grid()
    assert g.axis_names == ("z", "logZ", "lognH", "logNHI")
    assert g.shape == (2, 3, 4, 3) and g.ndim == 4 and g.n_species == 3
    assert g.stop_axis == "logNHI"
    assert g.index_of("CIV") == 1 and g.has("OVI") and not g.has("SiII")
    assert g.bounds()["lognH"] == (-4.0, -1.0)
    assert np.all(g.column("HI")[0, 0, 0, :] == [14.0, 15.0, 16.0])
    assert g.finite_mask.all()
    with pytest.raises(KeyError):
        g.index_of("SiII")
    assert "IonGrid" in g.describe()


def test_validation_errors():
    g = synthetic_grid()
    with pytest.raises(ValueError):
        IonGrid(g.axes, g.species, g.logN[..., :2], g.extras)
    with pytest.raises(ValueError):
        IonGrid({**g.axes, "bogus": np.array([1.0])}, g.species, g.logN)
    bad_axes = dict(g.axes)
    bad_axes["lognH"] = bad_axes["lognH"][::-1]
    with pytest.raises(ValueError):
        IonGrid(bad_axes, g.species, g.logN)
    with pytest.raises(ValueError):
        IonGrid(g.axes, ("HI", "HI", "OVI"), g.logN)
    with pytest.raises(ValueError):
        IonGrid(g.axes, g.species, g.logN, {"logT": np.zeros(3)})


def test_axis_order_is_canonical():
    g = synthetic_grid()
    shuffled = {k: g.axes[k] for k in ("lognH", "z", "logNHI", "logZ")}
    g2 = IonGrid(shuffled, g.species, g.logN, g.extras)
    assert g2.axis_names == ("z", "logZ", "lognH", "logNHI")


def test_save_load_roundtrip(tmp_path):
    g = synthetic_grid()
    g.meta["note"] = "hello"
    path = g.save(tmp_path / "grid.npz")
    back = IonGrid.load(path)
    assert back.species == g.species and back.axis_names == g.axis_names
    np.testing.assert_array_equal(back.logN, g.logN)
    for k in g.extras:
        np.testing.assert_array_equal(back.extras[k], g.extras[k])
    assert back.extras["ok"].dtype == bool
    assert back.meta["note"] == "hello" and back.meta["solar"]["name"] == "cloudy_default"


def test_slice_exact_linear_and_outside():
    g = synthetic_grid()
    exact = g.slice(lognH=-3.0)
    assert exact.axis_names == ("z", "logZ", "logNHI")
    np.testing.assert_array_equal(exact.logN, g.logN[:, :, 1, :, :])
    assert exact.meta["sliced"] == [{"axis": "lognH", "value": -3.0, "method": "exact"}]
    mid = g.slice(lognH=-2.5)
    np.testing.assert_allclose(mid.logN, 0.5 * (g.logN[:, :, 1] + g.logN[:, :, 2]))
    np.testing.assert_allclose(mid.extras["logT"], 0.5 * (g.extras["logT"][:, :, 1] + g.extras["logT"][:, :, 2]))
    assert mid.extras["ok"].dtype == bool
    with pytest.raises(ValueError):
        g.slice(lognH=-4.5)
    with pytest.raises(KeyError):
        g.slice(logT=4.0)
    both = g.slice(lognH=-3.0, logZ=-1.5)
    assert both.axis_names == ("z", "logNHI") and len(both.meta["sliced"]) == 2


def test_select_z():
    g = synthetic_grid(nz=2)  # z = 0.1, 0.2
    civ = g.column("CIV")
    mid = g.select_z(0.15)
    np.testing.assert_allclose(mid.column("CIV"), 0.5 * (civ[0] + civ[1]))
    assert mid.meta["z"] == 0.15 and "z" not in mid.axes
    np.testing.assert_array_equal(g.select_z(0.1).column("CIV"), civ[0])
    with pytest.raises(ValueError):
        g.select_z(0.5)
    single = g.slice(z=0.1)
    single.meta.pop("sliced")
    single_grid = IonGrid(single.axes, single.species, single.logN, single.extras, {"z": 0.1})
    assert single_grid.select_z(0.103) is single_grid
    with pytest.raises(ValueError):
        single_grid.select_z(0.2)
    one_z = IonGrid({"z": np.array([0.3]), **{k: v for k, v in g.axes.items() if k != "z"}}, g.species, g.logN[:1], {})
    assert one_z.select_z(0.304).axis_names == ("logZ", "lognH", "logNHI")
    with pytest.raises(ValueError):
        one_z.select_z(0.4)


def test_select_z_uneven_nodes():
    # hm12_nhi_v2 z nodes (equal steps in log phi, not in z)
    zs = np.array([0.05, 0.185, 0.35, 0.545, 0.8])
    base = synthetic_grid(nz=1)
    rest = {k: v for k, v in base.axes.items() if k != "z"}
    shape = (zs.size,) + base.logN.shape[1:]
    zg = zs.reshape(-1, 1, 1, 1, 1)
    # CIV linear in z (recovered exactly); OVI curved in z (exact node-distance weights)
    logN = np.broadcast_to(base.logN[:1], shape).copy()
    logN[..., 1] += 3.0 * zg[..., 0]
    logN[..., 2] += np.log10(1.0 + zg[..., 0]) * 4.0
    g = IonGrid({"z": zs, **rest}, base.species, logN, {})
    for z in (0.07, 0.185, 0.3, 0.6, 0.79):
        sl = g.select_z(z)
        np.testing.assert_allclose(sl.column("CIV"), base.column("CIV")[0] + 3.0 * z, atol=1e-12)
        hi = int(np.searchsorted(zs, z))
        if np.isclose(zs[min(hi, zs.size - 1)], z):
            expected = logN[hi, ..., 2]
        else:
            w = (z - zs[hi - 1]) / (zs[hi] - zs[hi - 1])
            expected = (1 - w) * logN[hi - 1, ..., 2] + w * logN[hi, ..., 2]
        np.testing.assert_allclose(sl.column("OVI"), expected, atol=1e-12)


def test_subset_and_ion_fraction():
    g = synthetic_grid()
    sub = g.subset(("OVI", "HI"))
    assert sub.species == ("OVI", "HI")
    np.testing.assert_array_equal(sub.column("OVI"), g.column("OVI"))
    f_hi = g.ion_fraction("HI")
    np.testing.assert_allclose(f_hi, g.column("HI") - g.extras["logNH_total"])
    f_civ = g.ion_fraction("CIV")
    logZ = g.axes["logZ"][None, :, None, None]
    expected = g.column("CIV") - g.extras["logNH_total"] - (SolarAbundances.cloudy_default().log_eps["C"] - 12.0) - logZ
    np.testing.assert_allclose(f_civ, expected)


def test_legacy_dat_loader(tmp_path):
    rows = ["z Z n_H NH T_cloudy N_HI N_CIV N_H_total log_tcool"]
    for Z in (-1.0, 0.0):
        for nH in (-3.0, -2.0):
            for NH in (17.0, 18.0):
                n_hi = 10 ** (NH - 3.0)
                n_civ = 0.0 if (Z == -1.0 and nH == -2.0 and NH == 17.0) else 10 ** (NH - 5.0 + Z)
                rows.append(f"0.5 {Z} {nH} {NH} 12345.0 {n_hi} {n_civ} {10 ** NH} nan")
    path = tmp_path / "full_grid.dat"
    path.write_text("\n".join(rows) + "\n")
    g = IonGrid.from_legacy_dat(path)
    assert g.axis_names == ("z", "logZ", "lognH", "logNH")
    assert g.shape == (1, 2, 2, 2) and g.species == ("HI", "CIV")
    np.testing.assert_allclose(g.column("HI")[0, :, :, 1], 15.0)
    assert g.column("CIV")[0, 0, 1, 0] == -30.0  # zero column floored
    np.testing.assert_allclose(g.extras["logNH_total"][0, 0, 0, :], [17.0, 18.0])
    np.testing.assert_allclose(g.extras["logT"], np.log10(12345.0))
    assert np.isnan(g.extras["log_tcool"]).all()
    assert g.meta["legacy"] and g.meta["z"] == 0.5
    # non-rectangular table
    path.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError):
        IonGrid.from_legacy_dat(path)
