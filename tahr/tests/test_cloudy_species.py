"""Ion-name conversions between tahr and Cloudy conventions."""

from __future__ import annotations

import pytest

from tahr.cloudy.species import (
    DEFAULT_ELEMENTS,
    atomic_species,
    charge_of,
    creation_energy_ev,
    element_of,
    from_cloudy,
    ion_name,
    is_atomic_ion,
    parse_ion,
    sort_by_creation_energy,
    stage_of,
    to_cloudy,
)


@pytest.mark.parametrize("ion", ["HI", "HII", "HeIII", "CIV", "NeVIII", "SiII", "FeIII", "NiII", "OVI"])
def test_parse_and_name_roundtrip(ion):
    element, stage = parse_ion(ion)
    assert ion_name(element, stage) == ion


def test_parse_values():
    assert parse_ion("CIV") == ("C", 4)
    assert element_of("NeVIII") == "Ne"
    assert stage_of("NeVIII") == 8
    assert charge_of("HI") == 0
    assert charge_of("CIV") == 3


@pytest.mark.parametrize(
    "ion, label",
    [("HI", "H"), ("HII", "H+"), ("HeIII", "He+2"), ("CII", "C+"), ("CIV", "C+3"), ("NeVIII", "Ne+7"), ("NeXI", "Ne+10")],
)
def test_cloudy_roundtrip(ion, label):
    assert to_cloudy(ion) == label
    assert from_cloudy(label) == ion


@pytest.mark.parametrize("label", ["H2", "H2*", "H-", "CH+", "^13CO", "H3+", "HeH+", "Xx+2", "C+7"])
def test_non_atomic_labels(label):
    assert from_cloudy(label) is None
    assert not is_atomic_ion(label)


@pytest.mark.parametrize("bad", ["C4", "Xx", "HXXX", "c iv", "", "HI "])
def test_bad_names_raise(bad):
    if bad == "HI ":  # surrounding whitespace is tolerated
        assert parse_ion(bad) == ("H", 1)
        return
    with pytest.raises(ValueError):
        parse_ion(bad)


def test_atomic_species_filter_and_order():
    labels = ["#junk", "H", "H+", "H2", "CH+", "O+5", "C+3", "C+", "Fe+2", "Zn+", "Ne+7", "^13CO"]
    got = atomic_species(labels, elements=DEFAULT_ELEMENTS)
    assert list(got) == ["HI", "HII", "CII", "CIV", "OVI", "NeVIII", "FeIII"]
    assert got["CIV"] == "C+3"
    assert "ZnII" not in got  # Zn is not in the default keep-list


def test_creation_energies():
    assert creation_energy_ev("HI") == 0.0
    assert creation_energy_ev("HII") == pytest.approx(13.598, abs=0.01)
    assert creation_energy_ev("CIV") == pytest.approx(47.888, abs=0.01)
    assert creation_energy_ev("CII") < creation_energy_ev("CIII") < creation_energy_ev("CIV")
    assert sort_by_creation_energy(["OVI", "HI", "CIV", "CII", "SiIII"]) == ["HI", "CII", "SiIII", "CIV", "OVI"]
