"""GridSpec: axis construction, prefixes and byte-exact Cloudy input rendering.

The ``.in`` fixtures under ``tahr/tests/data/cloudy`` are verbatim copies of files the
predecessor grid runner produced, so these tests are the golden-input gate in miniature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tahr.cloudy.spec import (
    CloudySpec,
    GridAxes,
    GridSpec,
    custom_arange,
    format_prefix_value,
    point_from_prefix,
    point_prefix,
    render_input,
    uvb_command,
)

FIX = Path(__file__).parent / "data" / "cloudy"


def test_custom_arange_reproduces_legacy_axes():
    Z = custom_arange(-4.1, 1.2, 0.3)
    assert len(Z) == 19 and Z[-2] == 1.0 and Z[-1] == 1.2  # end point appended, last step 0.2
    assert len(custom_arange(-8, -2, 0.25)) == 25
    assert len(custom_arange(15, 25, 0.5)) == 21
    fine = custom_arange(-3, 1.3, 0.1)
    assert len(fine) == 44 and fine[-1] == 1.3  # inclusive end point (legacy behaviour)
    assert not any(np.signbit(v) and v == 0 for v in fine)  # -0.0 is normalised to 0.0
    assert list(custom_arange(13.0, 19.0, 0.25)) == pytest.approx(list(np.arange(13.0, 19.01, 0.25)))
    with pytest.raises(ValueError):
        custom_arange(0, 1, 0)


@pytest.mark.parametrize(
    "value, text",
    [(15.0, "15"), (-2.0, "-2"), (-0.2, "-0.2"), (0.1163, "0.1163"), (0.0, "0"), (-0.0, "0"), (-2.25, "-2.25"), (4.5, "4.5")],
)
def test_prefix_value_format(value, text):
    assert format_prefix_value(value) == text


def test_point_prefix_roundtrip():
    point = {"z": 0.1163, "logZ": 0.1, "lognH": -2.25, "logNH": 15.5}
    assert point_prefix(point, "total") == "z=0.1163Z=0.1nh=-2.25NH=15.5"
    assert point_from_prefix("z=0.1163Z=0.1nh=-2.25NH=15.5.col") == point
    point_t = {"z": 0.5717, "logZ": -0.3, "lognH": -2.1, "logNHI": 13.4, "logT": 4.5}
    assert point_prefix(point_t, "neutral") == "z=0.5717Z=-0.3nh=-2.1NHI=13.4T=4.5"
    assert point_from_prefix("z=0.5717Z=-0.3nh=-2.1NHI=13.4T=4.5") == point_t
    assert point_from_prefix("z=0.1163Z=1.2nh=-2NH=15.in") == {"z": 0.1163, "logZ": 1.2, "lognH": -2.0, "logNH": 15.0}
    with pytest.raises(ValueError):
        point_from_prefix("nonsense")


def _lowz_spec(**cloudy):
    axes = GridAxes(
        z=[0.1163],
        logZ=custom_arange(-4.1, 1.2, 0.3),
        lognH=custom_arange(-8, -2, 0.25),
        logNH=custom_arange(15, 25, 0.5),
    )
    return GridSpec("lowz_test", axes, CloudySpec(**cloudy), stop="total")


def test_render_matches_legacy_stop_column_file():
    spec = _lowz_spec(uvb="HM12", save_averages=True, save_heating_cooling=True)
    point = {"z": 0.1163, "logZ": 0.1, "lognH": -2.25, "logNH": 15.5}
    assert render_input(spec, point) == (FIX / "pie_stopcolumn.in").read_text()


def test_render_matches_legacy_stop_neutral_file():
    axes = GridAxes(z=[0.55], logZ=[-0.3], lognH=[-0.2], logNHI=[14.3])
    spec = GridSpec("midz_test", axes, CloudySpec(uvb="HM12", uvb_z=0.5717, save_averages=False), stop="neutral")
    point = {"z": 0.55, "logZ": -0.3, "lognH": -0.2, "logNHI": 14.3}
    assert render_input(spec, point) == (FIX / "pie_stopneutral.in").read_text()


def test_render_matches_legacy_constant_temperature_file():
    axes = GridAxes(z=[0.5717], logZ=[-0.3], lognH=[-2.1], logNHI=[13.4], logT=[4.5])
    spec = GridSpec("midz_T", axes, CloudySpec(uvb="HM12", save_averages=True), stop="neutral")
    point = {"z": 0.5717, "logZ": -0.3, "lognH": -2.1, "logNHI": 13.4, "logT": 4.5}
    assert render_input(spec, point) == (FIX / "pie_constantT.in").read_text()


def test_render_matches_legacy_cie_file():
    axes = GridAxes(z=[0.5717], logZ=[-4.0], lognH=[-5.5], logNH=[18.0], logT=[4.0])
    cloudy = CloudySpec(uvb=None, include_cmb=False, cie=True, title="CGM CIE",
                        save_averages=True, save_heating_cooling=True)
    spec = GridSpec("midz_cie", axes, cloudy, stop="total")
    point = {"z": 0.5717, "logZ": -4.0, "lognH": -5.5, "logNH": 18.0, "logT": 4.0}
    assert render_input(spec, point) == (FIX / "cie.in").read_text()


def test_guard_and_extra_commands():
    axes = GridAxes(z=[0.1], logZ=[-1.0], lognH=[-4.0], logNHI=[18.0])
    cloudy = CloudySpec(stop_column_guard_log=22.5, extra_commands=("no molecules",))
    spec = GridSpec("guarded", axes, cloudy, stop="neutral")
    text = render_input(spec, {"z": 0.1, "logZ": -1.0, "lognH": -4.0, "logNHI": 18.0})
    lines = text.splitlines()
    i = lines.index("stop neutral column 18.0 log")
    assert lines[i + 1] == "stop column 22.5 log"
    assert lines[-1] == "iterate to convergence" and lines[-2] == "no molecules"
    assert text.endswith("\n")


def test_uvb_commands():
    assert uvb_command(CloudySpec(uvb="HM12"), 0.15) == "table HM12 redshift 0.15"
    assert uvb_command(CloudySpec(uvb="HM12", uvb_z=0.5717), 0.55) == "table HM12 redshift 0.5717"
    assert uvb_command(CloudySpec(uvb="KS19"), 0.15) == "table KS19 redshift 0.15"
    assert uvb_command(CloudySpec(uvb="KS19", ks19_q=16), 0.15) == "table KS19 redshift 0.15 1.0 16"
    assert uvb_command(CloudySpec(uvb=None), 0.15) is None
    assert uvb_command(CloudySpec(uvb_command='table SED "mine.sed" redshift {z}'), 0.2) == 'table SED "mine.sed" redshift 0.2'
    with pytest.raises(ValueError):
        CloudySpec(uvb="KS19", ks19_q=21)


def test_axes_and_points_order():
    spec = _lowz_spec()
    assert spec.axis_names == ("z", "logZ", "lognH", "logNH")
    assert spec.shape == (1, 19, 25, 21) and spec.n_points == 9975
    pts = list(spec.points())
    assert len(pts) == 9975
    assert pts[0] == {"z": 0.1163, "logZ": -4.1, "lognH": -8.0, "logNH": 15.0}
    assert pts[1]["logNH"] == 15.5  # last axis varies fastest (np.ndindex order)
    assert spec.point_at((0, 0, 0, 1)) == pts[1]
    assert spec.prefix(pts[0]) == "z=0.1163Z=-4.1nh=-8NH=15"


def test_yaml_roundtrip(tmp_path):
    spec = _lowz_spec(stop_column_guard_log=22.5, extra_commands=("no molecules",))
    path = spec.to_yaml(tmp_path / "spec.yaml")
    back = GridSpec.from_yaml(path)
    assert back == spec
    assert back.cloudy.extra_commands == ("no molecules",)


def test_from_ranges_and_validation():
    axes = GridAxes.from_ranges(z=[0.1], logZ={"start": -3, "stop": 1, "step": 0.5}, lognH=(-6, -1, 0.25), logNHI=(13, 19, 0.25))
    assert axes.shape == (1, 9, 21, 25)
    with pytest.raises(ValueError):
        GridAxes(z=[0.1], logZ=[0.0], lognH=[-3.0])  # no column axis
    with pytest.raises(ValueError):
        GridAxes(z=[0.1], logZ=[0.0], lognH=[-3.0], logNHI=[15.0], logNH=[18.0])  # both
    with pytest.raises(ValueError):
        GridAxes(z=[0.1], logZ=[0.0, -1.0], lognH=[-3.0], logNHI=[15.0])  # unsorted
    with pytest.raises(ValueError):
        GridSpec("x", GridAxes(z=[0.1], logZ=[0.0], lognH=[-3.0], logNH=[18.0]), stop="neutral")
    with pytest.raises(ValueError):
        GridSpec("x", GridAxes(z=[0.1], logZ=[0.0], lognH=[-3.0], logNH=[18.0]), CloudySpec(cie=True), stop="total")
    with pytest.raises(ValueError):
        GridSpec("bad name!", GridAxes(z=[0.1], logZ=[0.0], lognH=[-3.0], logNHI=[15.0]))
