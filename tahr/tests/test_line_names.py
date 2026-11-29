"""Line names: the <Ion>_<wavelength> rule, the alias mechanism, extend(), and the name
canonicalisation in windows, absorbers and per-line settings.

These tests build the alias catalog from ``greek_lyman.csv`` explicitly, so they do not
depend on which other alias tables are installed.
"""

from __future__ import annotations

import csv
import importlib.util
import warnings
from collections import defaultdict
from decimal import ROUND_DOWN, Decimal
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tahr.atomic import (CATALOG, BlockedLineNameError, LegacyLineNameWarning, LineCatalog)

DATA = files("tahr.data")
LINES_CSV = DATA / "lines.csv"
GREEK_CSV = DATA / "aliases" / "greek_lyman.csv"
REPO = Path(__file__).resolve().parents[2]
BUILDER = REPO / "scripts" / "build_lines_csv.py"


def _rows():
    with LINES_CSV.open("r") as fh:
        return list(csv.DictReader(fh))


def _trunc(lam: str, nd: int) -> str:
    return str(Decimal(lam).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_DOWN))


def _greek_catalog(extra=()):
    rows = LineCatalog.read_aliases([GREEK_CSV]) + list(extra)
    return LineCatalog(pd.read_csv(LINES_CSV.open("r")), aliases=rows)


# --------------------------------------------------------------------------- the naming rule
def test_names_follow_the_rule():
    """<Ion>_<int(lambda)>; colliding lines of one ion take the fewest truncated decimals
    that separate them."""
    rows = _rows()
    groups = defaultdict(list)
    for r in rows:
        groups[(r["ion"], _trunc(r["lam0_aa"], 0))].append(r)
    for (ion, whole), grp in groups.items():
        nd = 0
        if len(grp) > 1:
            nd = next(d for d in (1, 2) if len({_trunc(r["lam0_aa"], d) for r in grp}) == len(grp))
        for r in grp:
            assert r["tempname"] == f"{ion}_{_trunc(r['lam0_aa'], nd)}", r


def test_names_unique_and_collisions():
    names = [r["tempname"] for r in _rows()]
    assert len(names) == len(set(names)) == 129
    for n in ("HI_915.8", "HI_915.3", "OII_539.0", "OII_539.5", "OII_539.8", "CII_903.9",
              "CII_903.6", "NI_1200.7", "NI_1200.2", "NI_1199", "FeII_1063.9", "FeII_1063.1",
              "NaI_3303.3", "NaI_3303.9"):
        assert n in names


def test_builder_reproduces_committed_files(tmp_path):
    if not BUILDER.exists():
        pytest.skip("scripts/build_lines_csv.py is not available (installed package)")
    spec = importlib.util.spec_from_file_location("build_lines_csv", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out_lines, out_greek = tmp_path / "lines.csv", tmp_path / "greek_lyman.csv"
    mod.main(["--lines-out", str(out_lines), "--greek-out", str(out_greek)])
    assert out_lines.read_bytes() == LINES_CSV.read_bytes()
    assert out_greek.read_bytes() == GREEK_CSV.read_bytes()
    # recomputing every name from the rule gives the same names today
    rows, _ = mod.build(rename_all=True)
    assert [r["tempname"] for r in rows] == [r["tempname"] for r in _rows()]


def test_builder_new_row_takes_the_decimals():
    if not BUILDER.exists():
        pytest.skip("scripts/build_lines_csv.py is not available (installed package)")
    spec = importlib.util.spec_from_file_location("build_lines_csv", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"ion": "SiII", "lam0_aa": "1260.4221"}, {"ion": "SiII", "lam0_aa": "1260.6"}]
    names = mod.assign_names(rows, {("SiII", "1260.4221"): "SiII_1260"})
    assert names == ["SiII_1260", "SiII_1260.6"]


# --------------------------------------------------------------------------- aliases
def test_greek_names_resolve_to_the_right_lines():
    cat = _greek_catalog()
    expect = {"LyA": 1215.6701, "LyB": 1025.7223, "LyG": 972.5368, "LyD": 949.7431,
              "LyE": 937.8035, "LyZ": 930.7483, "LyH": 926.2257, "LyT": 923.1504,
              "LyI": 920.9631, "LyK": 919.3514, "LyL": 918.1294, "LyM": 917.1806,
              "LyN": 916.429, "LyX": 915.824, "LyO": 915.329}
    for alias, lam in expect.items():
        ref = cat.lookup(alias)
        assert abs(ref.lam0_aa - lam) < 1e-4, alias
        assert ref.tempname.startswith("HI_") and ref.ion == "HI"
    assert cat.canonical("LyG") == "HI_972"
    assert cat.canonical("LyD") == "HI_949"
    assert "LyG" in cat and cat.aliases["LyA"] == "HI_1215"


def test_alias_conflicts_are_errors():
    base = pd.read_csv(LINES_CSV.open("r"))
    two_targets = [{"alias": "X1", "tempname": "HI_1215", "status": "ok"},
                   {"alias": "X1", "tempname": "HI_1025", "status": "ok"}]
    with pytest.raises(ValueError, match="two targets"):
        LineCatalog(base, aliases=two_targets)
    with pytest.raises(ValueError, match="canonical"):
        LineCatalog(base, aliases=[{"alias": "HI_1025", "tempname": "HI_1215", "status": "ok"}])
    with pytest.raises(ValueError, match="not in the catalog"):
        LineCatalog(base, aliases=[{"alias": "X2", "tempname": "HI_1", "status": "ok"}])
    with pytest.raises(ValueError, match="status"):
        LineCatalog(base, aliases=[{"alias": "X3", "tempname": "HI_1215", "status": "maybe"}])
    # the same alias listed twice with the same target is fine
    LineCatalog(base, aliases=two_targets[:1] * 2)


def test_blocked_beats_other_entries_and_deprecated_warns():
    cat = _greek_catalog(extra=[
        {"alias": "LyG", "tempname": "HI_949", "status": "blocked", "note": "meanings differ"},
        {"alias": "OLD_1", "tempname": "CIV_1548", "status": "deprecated", "note": ""},
    ])
    with pytest.raises(BlockedLineNameError, match="meanings differ"):
        cat.lookup("LyG")
    with pytest.raises(BlockedLineNameError):
        "LyG" in cat
    assert cat.lookup("LyD").tempname == "HI_949"
    with pytest.warns(LegacyLineNameWarning, match="CIV_1548"):
        assert cat.lookup("OLD_1").tempname == "CIV_1548"
    assert "OLD_1" in cat


def test_extend_adds_and_refuses_clashes():
    cat = _greek_catalog()
    row = dict(tempname="OIV_787", ion="OIV", element_symbol="O", lam0_aa=787.711,
               gamma_hz=1.0e9, f=0.111, mass_amu=15.999)
    n0 = len(cat)
    cat.extend([row])
    assert len(cat) == n0 + 1 and cat.lookup("OIV_787").f == pytest.approx(0.111)
    cat.extend([row])                                  # same transition again: skipped
    cat.extend([dict(row, tempname="LyA", ion="HI", lam0_aa=1215.6701)])  # alias, same line
    assert len(cat) == n0 + 1
    with pytest.raises(ValueError, match="another transition"):
        cat.extend([dict(row, tempname="HI_1215", ion="HI", lam0_aa=1216.5)])
    with pytest.raises(ValueError, match="missing columns"):
        cat.extend([{"tempname": "X"}])


# --------------------------------------------------------------------------- at the door
def test_windows_absorbers_and_overrides_store_canonical_names():
    from tahr import build_voigt_absorber
    from tahr.windows import LineWindow, LineWindowSet

    ws = LineWindowSet.per_line(tempnames=["LyA", "HI_1025"], z=0.1, default_half_kms=100.0,
                                overrides={"HI_1215": 50.0, "LyB": 70.0})
    assert [w.tempname for w in ws.windows] == ["HI_1215", "HI_1025"]
    assert [w.velocity_ranges_kms for w in ws.windows] == [((-50.0, 50.0),), ((-70.0, 70.0),)]
    with pytest.raises(ValueError, match="two keys"):
        LineWindowSet.per_line(tempnames=["LyA"], z=0.1, default_half_kms=100.0,
                               overrides={"HI_1215": 50.0, "LyA": 70.0})
    direct = LineWindowSet(windows=(LineWindow("LyB", 0.1, ((-1.0, 1.0),)),))
    assert direct.windows[0].tempname == "HI_1025"
    ab = build_voigt_absorber(line_tempnames=["LyA", "LyB"], z=0.1,
                              broadening_spec={"kind": "thermal", "T_initial": 1e4,
                                               "b_other_initial": 10.0},
                              N_initial={"HI": 1e14})
    assert ab.line_tempnames == ("HI_1215", "HI_1025")


def test_from_mask_dict_canonicalises_and_rejects_unknown_names():
    from tahr.windows import LineWindowSet

    md = {"redshifts": [{"z": 0.2, "lines": ["LyA", "HI_1025"],
                         "vrange": {"HI_1215": [(-80.0, 80.0)], "LyB": [(-60.0, 60.0)]}}]}
    ws = LineWindowSet.from_mask_dict(md)
    assert [(w.tempname, w.velocity_ranges_kms) for w in ws.windows] == [
        ("HI_1215", ((-80.0, 80.0),)), ("HI_1025", ((-60.0, 60.0),))]
    with pytest.raises(KeyError):
        LineWindowSet.from_mask_dict({"redshifts": [{"z": 0.2, "lines": ["HI_1215"],
                                                     "vrange": {"NotALine": [(-1.0, 1.0)]}}]})


def test_continuum_mapping_accepts_aliases():
    from tahr.continuum import mosaic_from_windows
    from tahr.spectrum import Spectrum
    from tahr.windows import LineWindowSet

    wave = np.linspace(1330.0, 1345.0, 600)
    spec = Spectrum(wave_aa=wave, flux=np.ones_like(wave), sigma=np.full_like(wave, 0.05))
    ws = LineWindowSet.per_line(tempnames=["CII_1334"], z=0.003, default_half_kms=300.0)
    a = mosaic_from_windows(spec, ws, n_interior_knots={"CII_1334": 2})
    b = mosaic_from_windows(spec, ws, n_interior_knots={"CII_1334": 2, "LyA": 4})
    assert len(a.pieces) == len(b.pieces) == 1


def test_catalog_singleton_has_greek_aliases():
    """The bundled catalog resolves at least the Greek names that keep their meaning."""
    assert CATALOG.lookup("LyA").tempname == "HI_1215"
    assert CATALOG.lookup("LyB").tempname == "HI_1025"
    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacyLineNameWarning)
        assert CATALOG.lookup("LyE").tempname == "HI_937"
