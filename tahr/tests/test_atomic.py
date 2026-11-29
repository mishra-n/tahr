"""Tests for tahr.atomic."""

import pytest

from tahr.atomic import CATALOG, LineCatalog, LineRef


def test_catalog_singleton_loads():
    assert isinstance(CATALOG, LineCatalog)
    assert len(CATALOG) > 50


def test_catalog_lya():
    line = CATALOG.lookup("HI_1215")
    assert isinstance(line, LineRef)
    assert line.tempname == "HI_1215"
    assert line.ion == "HI"
    assert line.element_symbol == "H"
    assert abs(line.lam0_aa - 1215.6701) < 1e-3
    assert abs(line.f - 0.4164) < 1e-4
    # gamma is large; just check order of magnitude
    assert 1e8 < line.gamma_hz < 1e9


def test_catalog_lyman_series_names():
    names = ["HI_1215", "HI_1025", "HI_972", "HI_949", "HI_937", "HI_930", "HI_926", "HI_923",
             "HI_920", "HI_919", "HI_918", "HI_917", "HI_916", "HI_915.8", "HI_915.3"]
    for n in names:
        assert n in CATALOG
    waves = [CATALOG.lookup(n).lam0_aa for n in names]
    for i in range(len(waves) - 1):
        assert waves[i] > waves[i + 1]


def test_catalog_lyman_wavelengths():
    assert abs(CATALOG.lookup("HI_972").lam0_aa - 972.5368) < 1e-3  # Ly-gamma
    assert abs(CATALOG.lookup("HI_949").lam0_aa - 949.7431) < 1e-3  # Ly-delta
    assert abs(CATALOG.lookup("HI_930").lam0_aa - 930.7483) < 1e-3  # Ly-zeta
    assert abs(CATALOG.lookup("HI_923").lam0_aa - 923.1504) < 1e-3  # Ly-theta
    assert abs(CATALOG.lookup("HI_915.8").lam0_aa - 915.8240) < 1e-3  # Ly-xi


def test_catalog_greek_aliases_resolve():
    """LyA ... LyO are aliases with the standard Greek meaning (LyG = Ly-gamma = 972.54)."""
    assert CATALOG.lookup("LyA").tempname == "HI_1215"
    assert CATALOG.lookup("LyB").tempname == "HI_1025"
    assert CATALOG.lookup("LyE").tempname == "HI_937"
    assert CATALOG.lookup("LyO").tempname == "HI_915.3"


def test_catalog_ovi_doublet():
    o1 = CATALOG.lookup("OVI_1031")
    o2 = CATALOG.lookup("OVI_1037")
    assert o1.element_symbol == "O"
    assert o2.element_symbol == "O"
    assert abs(o1.lam0_aa - 1031.9261) < 1e-3
    assert abs(o2.lam0_aa - 1037.6167) < 1e-3
    # mass_amu must match for both
    assert o1.mass_amu == o2.mass_amu
    assert abs(o1.mass_amu - 15.999) < 0.01


def test_catalog_civ_doublet():
    c1 = CATALOG.lookup("CIV_1548")
    c2 = CATALOG.lookup("CIV_1550")
    assert abs(c1.lam0_aa - 1548.2049) < 1e-3
    assert abs(c2.lam0_aa - 1550.7785) < 1e-3
    assert abs(c1.mass_amu - 12.011) < 0.01


def test_catalog_ciii():
    c = CATALOG.lookup("CIII_977")
    assert c.tempname == "CIII_977"
    assert c.ion == "CIII"
    assert abs(c.lam0_aa - 977.0201) < 1e-3
    assert abs(c.f - 0.757) < 1e-3


def test_catalog_hei_mass():
    h = CATALOG.lookup("HeI_584")
    assert h.element_symbol == "He"
    assert abs(h.mass_amu - 4.0026) < 0.01


def test_catalog_feii_count():
    # atom.npy carries 30 FeII transitions; all are catalogued. The FUV
    # multiplet (1608, 1144) is needed by low-redshift neutral-gas fits.
    fe = CATALOG.df[CATALOG.df["ion"] == "FeII"]
    assert len(fe) == 30
    assert abs(CATALOG.lookup("FeII_1608").lam0_aa - 1608.4509) < 1e-3
    assert abs(CATALOG.lookup("FeII_1144").lam0_aa - 1144.9379) < 1e-3


def test_catalog_optical_doublets():
    """Na I D and Ca II H&K — optical resonance doublets (vacuum λ) for joint
    UV+optical fits."""
    d2 = CATALOG.lookup("NaI_5891")
    d1 = CATALOG.lookup("NaI_5897")
    assert d2.ion == "NaI" and d2.element_symbol == "Na"
    assert abs(d2.lam0_aa - 5891.5833) < 1e-2  # D2 (vacuum)
    assert abs(d1.lam0_aa - 5897.5581) < 1e-2  # D1 (vacuum)
    assert abs(d2.mass_amu - 22.99) < 0.1
    k = CATALOG.lookup("CaII_3934")
    h = CATALOG.lookup("CaII_3969")
    assert k.ion == "CaII" and k.element_symbol == "Ca"
    assert abs(k.lam0_aa - 3934.775) < 1e-2  # K (vacuum)
    assert abs(h.lam0_aa - 3969.590) < 1e-2  # H (vacuum)
    assert abs(k.mass_amu - 40.078) < 0.1


def test_catalog_alii_present():
    a = CATALOG.lookup("AlII_1670")
    assert a.element_symbol == "Al"
    assert abs(a.lam0_aa - 1670.7886) < 1e-3


def test_catalog_missing_tempname_raises():
    with pytest.raises(KeyError) as ei:
        CATALOG.lookup("NotARealLine")
    # message should be helpful
    assert "NotARealLine" in str(ei.value)


def test_catalog_lookup_many():
    refs = CATALOG.lookup_many(["HI_1215", "LyB", "OVI_1031"])
    assert len(refs) == 3
    assert all(isinstance(r, LineRef) for r in refs)
    assert [r.tempname for r in refs] == ["HI_1215", "HI_1025", "OVI_1031"]


def test_catalog_contains():
    assert "HI_1215" in CATALOG
    assert "LyA" in CATALOG
    assert "NotARealLine" not in CATALOG
