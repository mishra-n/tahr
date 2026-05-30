"""Tests for tahr.atomic."""

import pytest

from tahr.atomic import CATALOG, LineCatalog, LineRef


def test_catalog_singleton_loads():
    assert isinstance(CATALOG, LineCatalog)
    assert len(CATALOG) > 50


def test_catalog_lya():
    line = CATALOG.lookup("LyA")
    assert isinstance(line, LineRef)
    assert line.tempname == "LyA"
    assert line.ion == "HI"
    assert line.element_symbol == "H"
    assert abs(line.lam0_aa - 1215.6701) < 1e-3
    assert abs(line.f - 0.4164) < 1e-4
    # gamma is large; just check order of magnitude
    assert 1e8 < line.gamma_hz < 1e9


def test_catalog_lyman_series_length():
    # Legacy convention: D and G are swapped at positions 3/4 relative to Greek order.
    letters = "ABDGEZHTIKLMNXO"
    for L in letters:
        assert f"Ly{L}" in CATALOG


def test_catalog_lyman_legacy_naming():
    """Catalog matches legacy line_info.py conventions exactly, including the
    LyD/LyG swap at the 3rd/4th transitions."""
    # Note the swap: legacy calls 972.54 'LyD' and 949.74 'LyG', not the Greek convention.
    assert abs(CATALOG.lookup("LyD").lam0_aa - 972.5368) < 1e-3  # 3rd transition (physically γ)
    assert abs(CATALOG.lookup("LyG").lam0_aa - 949.7431) < 1e-3  # 4th transition (physically δ)
    # The rest follow standard Greek-letter-initial convention.
    assert abs(CATALOG.lookup("LyZ").lam0_aa - 930.7483) < 1e-3  # ζ
    assert abs(CATALOG.lookup("LyT").lam0_aa - 923.1504) < 1e-3  # θ
    assert abs(CATALOG.lookup("LyX").lam0_aa - 915.8240) < 1e-3  # ξ


def test_catalog_lyman_letters_decrease_in_wavelength():
    waves = [CATALOG.lookup(f"Ly{L}").lam0_aa for L in "ABDGEZHTIKLMNXO"]
    for i in range(len(waves) - 1):
        assert waves[i] > waves[i + 1]


def test_catalog_ovi_doublet():
    o1 = CATALOG.lookup("OVI_1")
    o2 = CATALOG.lookup("OVI_2")
    assert o1.element_symbol == "O"
    assert o2.element_symbol == "O"
    assert abs(o1.lam0_aa - 1031.9261) < 1e-3
    assert abs(o2.lam0_aa - 1037.6167) < 1e-3
    # mass_amu must match for both
    assert o1.mass_amu == o2.mass_amu
    assert abs(o1.mass_amu - 15.999) < 0.01


def test_catalog_civ_doublet():
    c1 = CATALOG.lookup("CIV_1")
    c2 = CATALOG.lookup("CIV_2")
    assert abs(c1.lam0_aa - 1548.2049) < 1e-3
    assert abs(c2.lam0_aa - 1550.7785) < 1e-3
    assert abs(c1.mass_amu - 12.011) < 0.01


def test_catalog_singleton_ciii():
    c = CATALOG.lookup("CIII")
    assert c.tempname == "CIII"
    assert c.ion == "CIII"
    assert abs(c.lam0_aa - 977.0201) < 1e-3
    assert abs(c.f - 0.757) < 1e-3


def test_catalog_singleton_heii_mass():
    h = CATALOG.lookup("HeI")
    assert h.element_symbol == "He"
    assert abs(h.mass_amu - 4.0026) < 0.01


def test_catalog_feii_count():
    # atom.npy carries 30 FeII transitions; all are catalogued. The FUV
    # multiplet (FeII_12, FeII_15) is needed by low-redshift neutral-gas fits.
    for i in range(1, 31):
        assert f"FeII_{i}" in CATALOG
    assert "FeII_31" not in CATALOG
    assert abs(CATALOG.lookup("FeII_12").lam0_aa - 1608.4509) < 1e-3
    assert abs(CATALOG.lookup("FeII_15").lam0_aa - 1144.9379) < 1e-3


def test_catalog_optical_doublets():
    """Na I D and Ca II H&K — optical resonance doublets (vacuum λ) for joint
    UV+optical fits."""
    d2 = CATALOG.lookup("NaI_1")
    d1 = CATALOG.lookup("NaI_2")
    assert d2.ion == "NaI" and d2.element_symbol == "Na"
    assert abs(d2.lam0_aa - 5891.5833) < 1e-2  # D2 (vacuum)
    assert abs(d1.lam0_aa - 5897.5581) < 1e-2  # D1 (vacuum)
    assert abs(d2.mass_amu - 22.99) < 0.1
    k = CATALOG.lookup("CaII_1")
    h = CATALOG.lookup("CaII_2")
    assert k.ion == "CaII" and k.element_symbol == "Ca"
    assert abs(k.lam0_aa - 3934.775) < 1e-2  # K (vacuum)
    assert abs(h.lam0_aa - 3969.590) < 1e-2  # H (vacuum)
    assert abs(k.mass_amu - 40.078) < 0.1


def test_catalog_alii_1_present():
    a = CATALOG.lookup("AlII_1")
    assert a.element_symbol == "Al"
    assert abs(a.lam0_aa - 1670.7886) < 1e-3


def test_catalog_missing_tempname_raises():
    with pytest.raises(KeyError) as ei:
        CATALOG.lookup("NotARealLine")
    # message should be helpful
    assert "NotARealLine" in str(ei.value)


def test_catalog_lookup_many():
    refs = CATALOG.lookup_many(["LyA", "LyB", "OVI_1"])
    assert len(refs) == 3
    assert all(isinstance(r, LineRef) for r in refs)
    assert refs[0].tempname == "LyA"


def test_catalog_contains():
    assert "LyA" in CATALOG
    assert "NotARealLine" not in CATALOG
