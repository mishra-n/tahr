"""assemble_grid on a synthetic output tree of fake .col/.avr/.out files."""

from __future__ import annotations

import numpy as np
import pytest

from tahr.cloudy.assemble import assemble_grid
from tahr.cloudy.spec import CloudySpec, GridAxes, GridSpec

LABELS = ["H", "H+", "H2", "C+", "C+3", "O+5", "Si+", "CH+", "^13CO"]


def small_spec(stop="neutral"):
    if stop == "neutral":
        axes = GridAxes(z=[0.1], logZ=[-1.0, 0.0], lognH=[-3.0, -2.0], logNHI=[15.0, 16.0])
    else:
        axes = GridAxes(z=[0.1], logZ=[-1.0, 0.0], lognH=[-3.0, -2.0], logNH=[17.0, 18.0])
    return GridSpec("fake", axes, CloudySpec(uvb="HM12"), stop=stop)


def fake_columns(point):
    logNHI = point.get("logNHI", point.get("logNH", 17.0) - 2.0)
    n_hi = 10 ** logNHI
    n_hp = 10 ** (logNHI + 2.0)
    civ = 10 ** (logNHI - 2.0 + point["logZ"] + 0.5 * point["lognH"])
    ovi = 10 ** (logNHI - 3.0 + point["logZ"])
    sii = 0.0  # trimmed by Cloudy -> exactly zero in the .col
    return [n_hi, n_hp, 1e-5, 10 ** (logNHI - 4.0), civ, ovi, sii, 1e-20, 1e-30]


def out_text(point, *, stop_reason="H0 column dens reached", exited_ok=True):
    Z = point["logZ"]
    comp = f"        H :  0.0000  He: -1.0000  C : {-3.6108 + Z:.4f}  N : {-4.0701 + Z:.4f}  O : {-3.3098 + Z:.4f}\n        Si: {-4.4597 + Z:.4f}  Fe: {-4.5498 + Z:.4f}\n"
    lines = [
        "                                                          Cloudy 22.02",
        "NOTE: using modified data in hm12_galaxy.ascii.",
        f"                       * metals {Z} log                                     *",
        "           U(1.0----):1.327E-04   U(4.0----):8.614E-06   T(En-Den):3.048E+00",
        "",
        "                                                  Gas Phase Chemical Composition",
        comp.rstrip("\n"),
        "",
        f"   Calculation stopped because {stop_reason}. Iteration 3 of 3",
        " Cloudy ends: 12 zones, 3 iterations. (single thread) ExecTime(s) 12.5",
        " [Stop in cdMain at maincl.cpp:593, Cloudy exited OK]" if exited_ok else " PROBLEM DISASTER",
    ]
    return "\n".join(lines) + "\n"


def write_tree(root, spec, *, skip=(), short=(), failed=(), columns=fake_columns):
    out = root / "output_files"
    out.mkdir(parents=True, exist_ok=True)
    for point in spec.points():
        prefix = spec.prefix(point)
        if prefix in skip:
            continue
        vals = list(columns(point))
        if prefix in short:  # the run stopped early: neutral column 0.5 dex short of the axis
            vals[0] = vals[0] / 10 ** 0.5
        header = "#column density " + "\t".join(LABELS)
        (out / f"{prefix}.col").write_text(header + "\n" + "\t".join(f"{v:.6e}" for v in vals) + "\n")
        (out / f"{prefix}.avr").write_text("#averages\t TEMP HYDR 1 1\n\t 1.000000e+04\n")
        (out / f"{prefix}.out").write_text(out_text(point, exited_ok=prefix not in failed))
    return out


def test_assemble_basic(tmp_path):
    spec = small_spec()
    write_tree(tmp_path, spec)
    grid = assemble_grid(spec, tmp_path)
    assert grid.axis_names == ("z", "logZ", "lognH", "logNHI") and grid.shape == (1, 2, 2, 2)
    assert grid.species == ("HI", "HII", "CII", "CIV", "OVI", "SiII")  # molecules dropped, element order
    np.testing.assert_allclose(grid.column("HI")[0, :, :, 0], 15.0)
    np.testing.assert_allclose(grid.column("CIV")[0, 1, 0, 1], 16.0 - 2.0 + 0.0 + 0.5 * -3.0)
    assert np.all(grid.column("SiII") == -30.0)
    np.testing.assert_allclose(grid.extras["logT"], 4.0)
    np.testing.assert_allclose(grid.extras["logU"], np.log10(1.327e-4))
    np.testing.assert_allclose(grid.extras["logNH_total"][0, 0, 0, 0], np.log10(10 ** 15 + 10 ** 17 + 2e-5))
    assert grid.extras["ok"].all() and grid.extras["stop_ok"].all()
    assert grid.extras["stop_code"][0, 0, 0, 0] == 2 and grid.extras["n_zones"][0, 0, 0, 0] == 12
    assert grid.meta["cloudy_version"] == "22.02" and grid.meta["uvb_modified_data_note"]
    assert grid.meta["solar_source"] == "out"
    assert grid.meta["solar"]["log_eps"]["C"] == pytest.approx(8.3892, abs=1e-3)
    assert grid.meta["report"]["n_ok"] == 8 and grid.meta["z"] == 0.1
    assert "stop neutral column 15.0 log" in grid.meta["example_input"]
    assert grid.finite_mask.all()


def test_missing_points(tmp_path):
    spec = small_spec()
    skipped = spec.prefix({"z": 0.1, "logZ": 0.0, "lognH": -2.0, "logNHI": 16.0})
    write_tree(tmp_path, spec, skip=(skipped,))
    with pytest.raises(FileNotFoundError):
        assemble_grid(spec, tmp_path)
    grid = assemble_grid(spec, tmp_path, allow_missing=True)
    assert np.isnan(grid.logN[0, 1, 1, 1]).all() and grid.finite_mask.sum() == 7
    assert not grid.extras["ok"][0, 1, 1, 1]
    assert grid.meta["report"]["n_missing"] == 1 and grid.meta["report"]["missing"] == [skipped]


def test_stop_mismatch_policies(tmp_path):
    spec = small_spec()
    short = spec.prefix({"z": 0.1, "logZ": -1.0, "lognH": -3.0, "logNHI": 15.0})
    write_tree(tmp_path, spec, short=(short,))
    grid = assemble_grid(spec, tmp_path)  # default policy: nan
    assert np.isnan(grid.logN[0, 0, 0, 0]).all() and not grid.extras["stop_ok"][0, 0, 0, 0]
    assert grid.extras["ok"][0, 0, 0, 0]
    kept = assemble_grid(spec, tmp_path, stop_mismatch="keep")
    assert kept.column("HI")[0, 0, 0, 0] == pytest.approx(14.5)
    assert not kept.extras["stop_ok"][0, 0, 0, 0] and kept.meta["report"]["n_stop_mismatch"] == 1
    with pytest.raises(ValueError):
        assemble_grid(spec, tmp_path, stop_mismatch="error")
    with pytest.raises(ValueError):
        assemble_grid(spec, tmp_path, stop_mismatch="bogus")


def test_failed_run_and_explicit_species(tmp_path):
    spec = small_spec(stop="total")
    bad = spec.prefix({"z": 0.1, "logZ": 0.0, "lognH": -3.0, "logNH": 18.0})
    write_tree(tmp_path, spec, failed=(bad,))
    grid = assemble_grid(spec, tmp_path, species=("HI", "CIV"), stop_mismatch="keep")
    assert grid.species == ("HI", "CIV")
    assert np.isnan(grid.logN[0, 1, 0, 1]).all() and not grid.extras["ok"][0, 1, 0, 1]
    assert grid.meta["report"]["n_failed"] == 1 and grid.meta["report"]["failed"] == [bad]
    # stop axis is logNH: achieved total column (H + H+ ...) is compared with the axis value
    assert grid.extras["stop_ok"][0, 0, 0, 0] == (abs(grid.extras["logNH_total"][0, 0, 0, 0] - 17.0) <= 0.02)


def test_no_output_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        assemble_grid(small_spec(), tmp_path / "nothing")
