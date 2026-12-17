"""The tabulated Voigt function against the exact one, over every damping and distance it is used for."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import wofz

pytest.importorskip("numba")

from tahr.fastlike import voigt_table as T

SWITCH_A, SWITCH_X = T.SWITCH_A, T.SWITCH_X         # where the number of terms changes


def _grids():
    a = np.unique(np.concatenate([[0.0, 1e-20], np.geomspace(1e-14, 0.5, 60), SWITCH_A,
                                  [np.nextafter(v, 1) for v in SWITCH_A[:-1]]]))
    x = np.concatenate([np.linspace(0, 17, 3401), np.geomspace(15, 1e7, 1500),
                        *[v * (1 + np.array([-1e-9, 0, 1e-9])) for v in SWITCH_X]])
    return a, np.concatenate([-x[::-1], x])


def test_relative_error_everywhere():
    """1e-12 relative, at every (a, x): the flux error is at most 0.37 times this for any column density."""
    a, x = _grids()
    worst = (0.0,)
    for v in a:
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = wofz(x + 1j * v).real
            r = np.abs(T.voigt_H_table(v, x) - ref)
            # a = 0 (no real line; 21 cm has ~1e-20) is a bare Gaussian. Below 1e-25 it cannot matter: the
            # largest strength, log N = 25 at b = 0.1 km/s, is ~1e15. Every a > 0 is tested everywhere.
            ok = ref > (1e-25 if v == 0 else 0.0)
            worst = max(worst, (float(np.max(r[ok] / ref[ok])), float(v), float(x[ok][np.argmax(r[ok] / ref[ok])])))
    assert worst[0] < 1e-12, worst


def test_against_60_digits():
    """scipy's wofz is itself only good to ~1e-13, so a sample is checked with mpmath."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    rng = np.random.default_rng(0)
    for _ in range(150):
        a = float(10 ** rng.uniform(-12, np.log10(0.5)))
        x = float(rng.uniform(0, 17) if rng.random() < 0.7 else 10 ** rng.uniform(1.2, 2.7))
        z = mp.mpc(x, a)
        exact = (mp.exp(-z * z) * mp.erfc(-1j * z)).real
        assert abs(float(mp.mpf(float(T.voigt_H_table(a, np.array([x]))[0])) / exact - 1)) < 3e-13, (a, x)


def test_no_systematic_error_where_lines_are():
    """Series cut too early leave an error of one sign, which adds up over lines and pixels: 5e-14 did, visibly.
    Over the damping of real lines (a > 1e-12) only rounding may be left, on both sides of every switch point."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    for a in (1.2e-12, 1e-8, 2e-4, *SWITCH_A, *(v * (1 + 1e-9) for v in SWITCH_A[:-1]), 0.05, 0.3):
        for x in (0.3, 2.1, 5.5, 9.7, *(v * (1 + e) for v in SWITCH_X for e in (-1e-9, 1e-9, 0.2)), 5e3):
            z = mp.mpc(x, a)
            if x < 60:
                exact = (mp.exp(-z * z) * mp.erfc(-1j * z)).real
            else:
                exact = (1j / (mp.sqrt(mp.pi) * z) * mp.fsum(mp.fac2(2 * k - 1) / (2 * z * z) ** k
                                                              for k in range(25))).real
            assert abs(float(mp.mpf(float(T.voigt_H_table(a, np.array([x]))[0])) / exact - 1)) < 3e-15, (a, x)


def test_symmetric_and_order_independent():
    x = np.random.default_rng(1).uniform(-400, 400, 2001)
    for a in (1e-6, 3e-3, 0.2):
        h = T.voigt_H_table(a, x)
        assert np.array_equal(h[::-1], T.voigt_H_table(a, x[::-1]))
        np.testing.assert_allclose(T.voigt_H_table(a, -x), h, rtol=1e-13)


def test_tau_matches_exact_and_segments_do_not_matter():
    rng = np.random.default_rng(2)
    n, nl = 4000, 14
    wave = np.linspace(1200.0, 1240.0, n)
    ptr = np.array([0, 5, 9, 14], np.int64)
    opz = 1 + rng.uniform(-3e-4, 3e-4, 3)
    nu0 = T.C_AS / rng.uniform(1195, 1245, nl)
    sD = 10 ** rng.uniform(-0.5, 2, nl) * nu0 / 2.99792458e5
    a, c = 10 ** rng.uniform(-8, np.log10(0.5), nl), 10 ** rng.uniform(-4, 5, nl)
    got, st = T.tau_table(wave, ptr, opz, nu0, sD, a, c)
    assert st == 0
    assert np.max(np.abs(got - T.tau_exact(wave, ptr, opz, nu0, sD, a, c))) < 1e-13
    cut, _ = T.tau_table(wave, ptr, opz, nu0, sD, a, c, seg=[0, 700, 701, 2500, n])
    assert np.array_equal(got, cut)


def test_damping_outside_the_table_is_refused():
    one = np.ones(1)
    for bad in (0.6, np.nan, np.inf):
        _, st = T.tau_table(np.linspace(1200, 1201, 5), np.array([0, 1], np.int64), one, one * 2.4e15, one * 1e11,
                            one * bad, one)
        assert st == 1
    with pytest.raises(ValueError):
        T.voigt_H_table(0.51, one)
