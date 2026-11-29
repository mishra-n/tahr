"""Cloudy output readers on real (trimmed) fixture files."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tahr.cloudy.abundances import SolarAbundances, parse_composition_block
from tahr.cloudy.parse import (
    STOP_REASON_CODES,
    digest_out_text,
    parse_out_text,
    read_averages,
    read_cooling,
    read_heating,
    read_out_summary,
    read_species_columns,
)

FIX = Path(__file__).parent / "data" / "cloudy"


def test_read_species_columns():
    cols = read_species_columns(FIX / "sample.col")
    assert len(cols) == 629
    assert "H" in cols and "H+" in cols and "C+3" in cols and "CH+" in cols
    # the run was "stop column 15.5 log": total hydrogen column reached within a zone
    assert math.log10(cols["H"] + cols["H+"]) == pytest.approx(15.5, abs=0.02)
    assert cols["C+3"] > 0


def test_read_averages():
    assert read_averages(FIX / "sample.avr")["T_H_K"] == pytest.approx(5026.46, rel=1e-6)


def test_read_out_summary_fixture():
    s = read_out_summary(FIX / "sample_trimmed.out")
    assert s.exited_ok
    assert s.exec_time_s == pytest.approx(52.73)
    assert s.n_zones == 33 and s.n_iterations == 3
    assert s.n_warnings == 0 and s.n_cautions == 0
    assert s.version == "22.02"
    assert s.log_U_1ryd == pytest.approx(math.log10(1.327e-4), abs=1e-6)
    assert s.metals_log == pytest.approx(0.1)
    assert s.composition["C"] == pytest.approx(-3.5108)
    assert s.composition["He"] == pytest.approx(-1.0)
    assert s.modified_data_note
    assert s.stop_reason is None  # the trimmed fixture drops the per-iteration lines


def test_stop_reason_and_counts():
    text = (
        "Cloudy 22.02\n"
        "   Calculation stopped because H column dens reached. Iteration 1 of 10\n"
        "   Calculation stopped because outer radius reached. Iteration 3 of 3\n"
        " Cloudy ends: 277 zones, 3 iterations, 1 caution, 2 warnings. (single thread) ExecTime(s) 832.80\n"
        " [Stop in cdMain at maincl.cpp:593, Cloudy exited OK]\n"
    )
    s = parse_out_text(text)
    assert s.stop_reason == "outer radius reached"
    assert s.stop_code == STOP_REASON_CODES["outer radius reached"]
    assert s.n_cautions == 1 and s.n_warnings == 2 and s.n_zones == 277
    assert s.exec_time_s == pytest.approx(832.80)
    assert math.isnan(s.log_U_1ryd)
    bad = parse_out_text("Cloudy 22.02\n PROBLEM DISASTER something\n")
    assert not bad.exited_ok and bad.stop_code == 0


def test_solar_table_from_out_block():
    text = (FIX / "sample_trimmed.out").read_text()
    block = parse_composition_block(text)
    assert block["O"] == pytest.approx(-3.2098)
    solar = SolarAbundances.from_out_text(text, metals_log=0.1)
    assert solar.log_eps["H"] == pytest.approx(12.0)
    assert solar.log_eps["He"] == pytest.approx(11.0)
    assert solar.log_eps["C"] == pytest.approx(8.3892, abs=1e-3)
    assert solar.log_eps["O"] == pytest.approx(8.6902, abs=1e-3)
    # Cloudy 22.02's default.abn mix, not Asplund09
    ref = SolarAbundances.cloudy_default()
    for el in ("C", "N", "O", "Si", "Fe", "Ne"):
        assert solar.log_eps[el] == pytest.approx(ref.log_eps[el], abs=0.002)
    assert SolarAbundances.asplund09().log_eps["C"] == 8.43


def test_digest_keeps_what_the_assembler_needs():
    text = (FIX / "sample_trimmed.out").read_text()
    text = text.replace("   [... trimmed for the tahr test fixture ...]", "   Calculation stopped because H column dens reached. Iteration 3 of 3")
    digest = digest_out_text(text, n_head_lines=60)
    assert len(digest) < len(text) + 200
    a, b = parse_out_text(text), parse_out_text(digest)
    assert b.exited_ok and b.exec_time_s == a.exec_time_s and b.n_zones == a.n_zones
    assert b.log_U_1ryd == a.log_U_1ryd and b.composition == a.composition
    assert b.stop_reason == "H column dens reached"


def test_read_cooling_and_heating_take_the_last_zone(tmp_path):
    """Both formats share their first four columns and diverge into variable label/fraction pairs."""
    head = "#depth cm\tTemp K\tHtot erg/cm3/s\tCtot erg/cm3/s\tAdve Ctot erg/cm3/s\tcool fracs\n"
    body = ("1.0e21\t2.0e4\t1.1e-32\t2.2e-32\t0.0\tO  4 0.0\t0.21\tHe 2\t0.13\n"
            "9.0e21\t3.0e4\t1.5e-32\t4.5e-32\t0.0\tO  5 0.0\t0.30\n")
    cool = tmp_path / "x.cool"
    cool.write_text(head + body)
    got = read_cooling(cool)
    assert got["depth_cm"] == pytest.approx(9.0e21)      # last zone, not the first
    assert got["T_K"] == pytest.approx(3.0e4)
    assert got["Htot"] == pytest.approx(1.5e-32)
    assert got["Ctot"] == pytest.approx(4.5e-32)

    heat = tmp_path / "x.heat"
    heat.write_text(head.replace("cool fracs", "heat fracs") + body)
    assert read_heating(heat) == got                      # the shared columns must agree

    (tmp_path / "empty.cool").write_text(head)
    with pytest.raises(ValueError):
        read_cooling(tmp_path / "empty.cool")
