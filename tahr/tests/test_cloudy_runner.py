"""run_grid end to end with a fake `cloudy` executable (a shell script)."""

from __future__ import annotations

import json
import os
import stat

import pytest

from tahr.cloudy.assemble import assemble_grid
from tahr.cloudy.runner import check_grid, estimate_cost, run_cloudy_once, run_grid
from tahr.cloudy.spec import CloudySpec, GridAxes, GridSpec

FAKE_CLOUDY = r"""#!/bin/bash
# Fake Cloudy: reads the input on stdin, writes .col/.avr for the "save" prefix, prints a log.
input=$(cat)
prefix=$(echo "$input" | sed -n 's/.*save species column density last "\(.*\)\.col" all.*/\1/p')
hden=$(echo "$input" | sed -n 's/^hden \(.*\) log$/\1/p')
if echo "$input" | grep -q "hden -9.0 log"; then echo " PROBLEM DISASTER fake failure"; exit 1; fi
if echo "$input" | grep -q "hden -8.0 log"; then sleep 5; fi
echo "                                                          Cloudy 22.02"
echo "NOTE: using modified data in hm12_galaxy.ascii."
echo "                       * metals 0.0 log     *"
echo "           U(1.0----):1.000E-03   U(4.0----):8.614E-06"
echo ""
echo "                                                  Gas Phase Chemical Composition"
echo "        H :  0.0000  He: -1.0000  C : -3.6108  O : -3.3098  Si: -4.4597"
echo ""
printf '#column density H\tH+\tC+3\tO+5\n' > "$prefix.col"
printf '1.000000e+15\t1.000000e+17\t1.000000e+13\t1.000000e+12\n' >> "$prefix.col"
printf '#averages\t TEMP HYDR 1 1\n\t 1.000000e+04\n' > "$prefix.avr"
echo "   Calculation stopped because H0 column dens reached. Iteration 2 of 2"
echo " Cloudy ends: 5 zones, 2 iterations. (single thread) ExecTime(s) 0.42"
echo " [Stop in cdMain at maincl.cpp:593, Cloudy exited OK]"
"""


@pytest.fixture()
def fake_env(tmp_path):
    exe = tmp_path / "cloudy.exe"
    exe.write_text(FAKE_CLOUDY)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    data = tmp_path / "data"
    data.mkdir()
    return exe, data


def small_spec(lognH=(-3.0, -2.0)):
    axes = GridAxes(z=[0.1], logZ=[-1.0, 0.0], lognH=list(lognH), logNHI=[15.0])
    return GridSpec("fake_grid", axes, CloudySpec(uvb="HM12"), stop="neutral")


def test_run_cloudy_once_and_policies(fake_env, tmp_path):
    exe, data = fake_env
    spec = small_spec()
    point = next(spec.points())
    from tahr.cloudy.spec import render_input

    text = render_input(spec, point)
    work = tmp_path / "work"
    res = run_cloudy_once(text, work, spec.prefix(point), cloudy_exe=exe, data_path=data, timeout_s=30, out_policy="digest")
    assert res.status == "ok" and res.exec_time_s == pytest.approx(0.42) and res.n_zones == 5
    assert res.stop_reason == "H0 column dens reached"
    assert (work / f"{spec.prefix(point)}.col").is_file()
    assert (work / f"{spec.prefix(point)}.outdigest").is_file() and not (work / f"{spec.prefix(point)}.out").exists()
    res2 = run_cloudy_once(text, work, spec.prefix(point), cloudy_exe=exe, data_path=data, timeout_s=30, out_policy="gzip")
    assert res2.status == "ok" and (work / f"{spec.prefix(point)}.out.gz").is_file()
    assert not (work / f"{spec.prefix(point)}.outdigest").exists()
    with pytest.raises(ValueError):
        run_cloudy_once(text, work, "x", cloudy_exe=exe, data_path=data, out_policy="bogus")


def test_run_grid_resume_and_status(fake_env, tmp_path):
    exe, data = fake_env
    spec = small_spec()
    out = tmp_path / "grid"
    report = run_grid(spec, out, cloudy_exe=exe, data_path=data, n_workers=2, timeout_s=30,
                      allow_protected=True, progress=False, verify=False)
    assert report.n_ok == 4 and report.n_failed == 0 and not report.failed
    assert (out / "spec.yaml").is_file() and (out / "run_report.json").is_file()
    lines = (out / "status.jsonl").read_text().splitlines()
    assert len(lines) == 4 and all(json.loads(ln)["status"] == "ok" for ln in lines)
    assert len(list((out / "input_files").glob("*.in"))) == 4
    st = check_grid(spec, out)
    assert st.complete and st.summary().startswith("4/4 done")
    # resume: nothing to do
    again = run_grid(spec, out, cloudy_exe=exe, data_path=data, n_workers=2, allow_protected=True, progress=False, verify=False)
    assert again.n_skipped == 4 and again.n_ok == 0
    # the tree assembles into a grid (digest files carry U, composition, version)
    grid = assemble_grid(spec, out)
    assert grid.species == ("HI", "HII", "CIV", "OVI")
    assert grid.extras["ok"].all() and grid.meta["cloudy_version"] == "22.02"
    assert grid.extras["logU"][0, 0, 0, 0] == pytest.approx(-3.0)


def test_run_grid_failure_timeout_and_protected_guard(fake_env, tmp_path, monkeypatch):
    exe, data = fake_env
    spec = small_spec(lognH=(-9.0, -8.0, -2.0))  # -9 fails, -8 sleeps past the timeout
    out = tmp_path / "grid2"
    report = run_grid(spec, out, cloudy_exe=exe, data_path=data, n_workers=3, timeout_s=1.5,
                      allow_protected=True, progress=False, verify=False, retry_failed=False)
    assert report.n_ok == 2 and report.n_failed == 2 and report.n_timeout == 2
    st = check_grid(spec, out)
    assert len(st.failed) == 4 and len(st.done) == 2
    # failed runs keep their full .out
    failed_outs = [p for p in (out / "output_files").glob("*.out")]
    assert len(failed_outs) >= 2
    # a directory the site configuration protects is refused unless allow_protected=True
    protected = tmp_path / "protected"
    monkeypatch.setenv("TAHR_CLOUDY_PROTECT", str(protected))
    with pytest.raises(ValueError, match="protects"):
        run_grid(spec, protected / "grid", cloudy_exe=exe, data_path=data, verify=False, progress=False)
    assert not (protected / "grid").exists()
    with pytest.raises(FileNotFoundError):
        assemble_grid(spec, out)
    grid = assemble_grid(spec, out, allow_missing=True)
    assert grid.finite_mask.sum() == 2


def test_estimate_cost():
    spec = small_spec()
    cost = estimate_cost(spec)
    assert cost["n_points"] == 4 and cost["core_hours"] > 0
    guarded = GridSpec("g", spec.axes, CloudySpec(stop_column_guard_log=22.5), stop="neutral")
    assert estimate_cost(guarded)["seconds_per_model"] < estimate_cost(spec)["seconds_per_model"]
