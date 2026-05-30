"""Tests for tahr._units._strip_units boundary helper."""

import numpy as np
import pytest
from astropy import units as u

from tahr._units import _strip_units


def test_strip_units_plain_float():
    assert _strip_units(3.5, u.km / u.s) == 3.5


def test_strip_units_plain_int():
    assert _strip_units(5, u.km / u.s) == 5.0


def test_strip_units_numpy_float():
    assert _strip_units(np.float64(2.7), u.K) == pytest.approx(2.7)


def test_strip_units_quantity_same_unit():
    assert _strip_units(3.5 * u.km / u.s, u.km / u.s) == 3.5


def test_strip_units_quantity_convertible_unit():
    # 1000 m/s → 1 km/s
    assert _strip_units(1000 * u.m / u.s, u.km / u.s) == pytest.approx(1.0)


def test_strip_units_quantity_to_K():
    assert _strip_units(1.0e4 * u.K, u.K) == 1e4


def test_strip_units_rejects_strings():
    with pytest.raises(TypeError):
        _strip_units("3.5", u.km / u.s)


def test_strip_units_rejects_lists():
    with pytest.raises(TypeError):
        _strip_units([1.0, 2.0], u.km / u.s)


def test_strip_units_returns_python_float():
    result = _strip_units(5.5 * u.km / u.s, u.km / u.s)
    assert type(result) is float
