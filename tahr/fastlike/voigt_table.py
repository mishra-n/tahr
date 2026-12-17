"""A second numba Voigt function: table near line centre, asymptotic series in the wings.

Same quantity as :mod:`tahr.fastlike.voigt`, ``H(a, x) = Re[w(x + i a)]``, faster and closer to the exact
function (relative error ~1e-14 instead of ~1e-6). Used by the thread backend
(:mod:`tahr.fastlike.batch`); the other backends keep :mod:`tahr.fastlike.voigt`.

Per line, with ``x`` the distance from line centre in Doppler widths:

* ``|x| < 16``: ``H = sum_m a^m H_m(x)``, 6 to 26 orders depending on ``a``. Every ``H_m`` is a tabulated
  piecewise polynomial, so the sum over ``m`` is done once per line, on the polynomial coefficients, and each
  pixel costs one degree-11 polynomial.
* ``|x| >= 16``, ``a <= 5e-3``: the terms in ``a``, ``a^3`` and ``a^5`` of the asymptotic series in ``1/x^2`` (9, 5
  or 3 powers for ``|x|`` up to 60, up to 600, and beyond).
* ``|x| >= 16``, ``5e-3 < a <= 0.5``: the full asymptotic series in ``1/(x + i a)^2``, in real arithmetic.
* ``a > 0.5`` or not finite: not evaluated here. :func:`tau_table` returns 1 and the caller uses the exact function.

The coefficients are in ``voigt_table.npz``, computed once with 60-digit arithmetic (mpmath).
No fastmath, no truncated wings, no grouping of lines. Every series is cut where the first term left out is below
1e-15 of the sum: such a remainder has the same sign in every pixel, so over hundreds of lines and thousands of pixels
it adds up in the log-likelihood, unlike rounding.

This module MUST NOT import jax or tahr (see ``fastlike/model.py``).
"""

from __future__ import annotations

import os
from collections import namedtuple

import numpy as np
from scipy.special import wofz

from ._constants import C_AS

__all__ = ["A_MAX", "VoigtTable", "load_table", "table_available", "tau_table", "voigt_H_table",
           "tau_exact"]

A_MAX = 0.5                       # largest damping evaluated with the table
# below a ~ 1e-28 (no real line: the catalog's smallest is ~1e-12) the Gaussian core beyond x ~ 8 loses relative
# accuracy; the absolute error there stays below 1e-40
_A_REAL = 5e-3                    # up to here the a, a^3 and a^5 terms are enough in the wings
_X1, _X2, _X3 = 16.0, 60.0, 600.0  # |x|: end of the table, of the 9-term and of the 5-term series
SWITCH_X = (_X1, _X2, _X3)
SWITCH_A = (5e-4, _A_REAL, 1e-2, A_MAX)
_SQRT_PI = float(np.sqrt(np.pi))

VoigtTable = namedtuple("VoigtTable", ["T", "A0", "A1", "A2", "CK"])
_TABLE = None


def load_table() -> VoigtTable:
    """The coefficient arrays (read once per process)."""
    global _TABLE
    if _TABLE is None:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "voigt_table.npz")) as z:
            _TABLE = VoigtTable(*(np.ascontiguousarray(z[k], np.float64) for k in VoigtTable._fields))
    return _TABLE


try:
    from numba import njit
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numba genuinely unavailable
    _HAVE_NUMBA = False

    def njit(*_a, **_k):
        return lambda f: f

_JIT = dict(cache=True, error_model="numpy", nogil=True)

# Loops run over ``range(s.size)`` of array SLICES on purpose: with an index range inside a longer array numba
# must allow for negative indices, and the loop is no longer vectorized (3x slower on AVX-512).


@njit(**_JIT)
def _combine(a, nt, k0, k1, T, C):
    """C[j, k0:k1] = sum_{m < nt} a^m T[m, j, k0:k1]: one polynomial table for this line."""
    for j in range(12):
        c = C[j, k0:k1]
        for k in range(c.size):
            c[k] = 0.0
        p = 1.0
        for m in range(nt):
            t = T[m, j, k0:k1]
            for k in range(c.size):
                c[k] += p * t[k]
            p *= a


@njit(**_JIT)
def _core(tau, nu, n0, isd, cf, C):
    c0, c1, c2, c3, c4, c5 = C[0], C[1], C[2], C[3], C[4], C[5]
    c6, c7, c8, c9, c10, c11 = C[6], C[7], C[8], C[9], C[10], C[11]
    for i in range(nu.size):
        ax = abs((nu[i] - n0) * isd)
        k = np.uint32(min(ax * 16.0, 255.0))
        d = ax - (k + 0.5) * 0.0625
        tau[i] += cf * (((((((((((c11[k] * d + c10[k]) * d + c9[k]) * d + c8[k]) * d + c7[k]) * d + c6[k])
                             * d + c5[k]) * d + c4[k]) * d + c3[k]) * d + c2[k]) * d + c1[k]) * d + c0[k])


@njit(**_JIT)
def _wing9(tau, nu, n0, isd, c0, c1, c2, A0, A1, A2):
    e0 = c0 * A0[0]
    e1 = c0 * A0[1] + c1 * A1[0]
    e2 = c0 * A0[2] + c1 * A1[1] + c2 * A2[0]
    e3 = c0 * A0[3] + c1 * A1[2] + c2 * A2[1]
    e4 = c0 * A0[4] + c1 * A1[3] + c2 * A2[2]
    e5 = c0 * A0[5] + c1 * A1[4] + c2 * A2[3]
    e6 = c0 * A0[6] + c1 * A1[5] + c2 * A2[4]
    e7 = c0 * A0[7] + c1 * A1[6] + c2 * A2[5]
    e8 = c0 * A0[8] + c1 * A1[7] + c2 * A2[6]
    for i in range(nu.size):
        x = (nu[i] - n0) * isd
        t = 1.0 / (x * x)
        tau[i] += t * ((((((((e8 * t + e7) * t + e6) * t + e5) * t + e4) * t + e3) * t + e2) * t + e1) * t + e0)


@njit(**_JIT)
def _wing5(tau, nu, n0, isd, c0, c1, c2, A0, A1, A2):
    e0 = c0 * A0[0]
    e1 = c0 * A0[1] + c1 * A1[0]
    e2 = c0 * A0[2] + c1 * A1[1] + c2 * A2[0]
    e3 = c0 * A0[3] + c1 * A1[2] + c2 * A2[1]
    e4 = c0 * A0[4] + c1 * A1[3] + c2 * A2[2]
    for i in range(nu.size):
        x = (nu[i] - n0) * isd
        t = 1.0 / (x * x)
        tau[i] += t * ((((e4 * t + e3) * t + e2) * t + e1) * t + e0)


@njit(**_JIT)
def _wing3(tau, nu, n0, isd, c0, c1, c2, A0, A1, A2):
    e0 = c0 * A0[0]
    e1 = c0 * A0[1] + c1 * A1[0]
    e2 = c0 * A0[2] + c1 * A1[1] + c2 * A2[0]
    for i in range(nu.size):
        x = (nu[i] - n0) * isd
        t = 1.0 / (x * x)
        tau[i] += t * ((e2 * t + e1) * t + e0)


# The full series, for colder lines: with 1/z = (x - i a) t, t = 1/(x^2 + a^2), w = 1/z^2 and
# P(w) = sum_k CK[k] w^k,  H = Re[i P(w) / (z sqrt(pi))] = t (a Re P - x Im P) / sqrt(pi).
# Im P is proportional to a, so nothing cancels.
@njit(**_JIT)
def _wing_complex9(tau, nu, n0, isd, a, cf, CK):
    k0, k1, k2, k3, k4 = CK[0], CK[1], CK[2], CK[3], CK[4]
    k5, k6, k7, k8 = CK[5], CK[6], CK[7], CK[8]
    a2 = a * a
    c = cf / _SQRT_PI
    for i in range(nu.size):
        x = (nu[i] - n0) * isd
        x2 = x * x
        t = 1.0 / (x2 + a2)
        wr = (x2 - a2) * t * t
        wi = -2.0 * x * a * t * t
        pr = k7 + k8 * wr
        pi = k8 * wi
        q = k6 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        pr = k5 + (q * wr - pi * wi)
        pi = q * wi + pi * wr
        q = k4 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        pr = k3 + (q * wr - pi * wi)
        pi = q * wi + pi * wr
        q = k2 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        pr = k1 + (q * wr - pi * wi)
        pi = q * wi + pi * wr
        q = k0 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        tau[i] += c * t * (a * q - x * pi)


@njit(**_JIT)
def _wing_complex6(tau, nu, n0, isd, a, cf, CK):
    k0, k1, k2, k3, k4, k5 = CK[0], CK[1], CK[2], CK[3], CK[4], CK[5]
    a2 = a * a
    c = cf / _SQRT_PI
    for i in range(nu.size):
        x = (nu[i] - n0) * isd
        x2 = x * x
        t = 1.0 / (x2 + a2)
        wr = (x2 - a2) * t * t
        wi = -2.0 * x * a * t * t
        pr = k4 + k5 * wr
        pi = k5 * wi
        q = k3 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        pr = k2 + (q * wr - pi * wi)
        pi = q * wi + pi * wr
        q = k1 + (pr * wr - pi * wi)
        pi = pr * wi + pi * wr
        pr = k0 + (q * wr - pi * wi)
        pi = q * wi + pi * wr
        tau[i] += c * t * (a * pr - x * pi)


@njit(**_JIT)
def _split(nu, lo, v):
    """First index >= lo with nu[i] <= v (nu non-increasing)."""
    hi = nu.size
    while lo < hi:
        mid = (lo + hi) // 2
        if nu[mid] > v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(**_JIT)
def _add_line(tau, nu, n0, sd, a, cf, V, C):
    """tau += cf * H(a, (nu - n0) / sd) for one line; nu non-increasing; a in [0, A_MAX]."""
    n = nu.size
    isd = 1.0 / sd
    b1 = _split(nu, 0, n0 + _X3 * sd)
    b2 = _split(nu, b1, n0 + _X2 * sd)
    b3 = _split(nu, b2, n0 + _X1 * sd)
    b4 = _split(nu, b3, n0 - _X1 * sd)
    b5 = _split(nu, b4, n0 - _X2 * sd)
    b6 = _split(nu, b5, n0 - _X3 * sd)
    if a <= _A_REAL:
        c0 = cf * a
        c1 = c0 * a * a
        c2 = c1 * a * a
        _wing3(tau[0:b1], nu[0:b1], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
        _wing5(tau[b1:b2], nu[b1:b2], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
        _wing9(tau[b2:b3], nu[b2:b3], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
        _wing9(tau[b4:b5], nu[b4:b5], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
        _wing5(tau[b5:b6], nu[b5:b6], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
        _wing3(tau[b6:n], nu[b6:n], n0, isd, c0, c1, c2, V.A0, V.A1, V.A2)
    else:
        _wing_complex6(tau[0:b2], nu[0:b2], n0, isd, a, cf, V.CK)
        _wing_complex9(tau[b2:b3], nu[b2:b3], n0, isd, a, cf, V.CK)
        _wing_complex9(tau[b4:b5], nu[b4:b5], n0, isd, a, cf, V.CK)
        _wing_complex6(tau[b5:n], nu[b5:n], n0, isd, a, cf, V.CK)
    if b4 > b3:
        x0, x1 = (nu[b3] - n0) * isd, (nu[b4 - 1] - n0) * isd        # largest, smallest x of the core
        far = max(abs(x0), abs(x1))
        near = 0.0 if (x0 >= 0.0 and x1 <= 0.0) else min(abs(x0), abs(x1))
        nt = 6 if a <= 5e-4 else 10 if a <= 1e-2 else 26
        _combine(a, nt, int(min(near * 16.0, 255.0)), int(min(far * 16.0, 255.0)) + 1, V.T, C)
        _core(tau[b3:b4], nu[b3:b4], n0, isd, cf, C)


@njit(**_JIT)
def _tau_table_kernel(wave_tau, seg, abs_ptr, opz, nu0, sigma_D, a, coef, V, nu, tau, C, out):
    for j in range(a.size):
        if not (a[j] <= A_MAX) or not (sigma_D[j] > 0.0):            # NaN fails too
            return 1
    n = wave_tau.size
    for i in range(n):
        tau[i] = 0.0
    for k in range(opz.size):
        o = opz[k]
        for i in range(n):
            nu[i] = C_AS / (wave_tau[i] / o)
        for s in range(seg.size - 1):
            s0, s1 = seg[s], seg[s + 1]
            for j in range(abs_ptr[k], abs_ptr[k + 1]):
                _add_line(tau[s0:s1], nu[s0:s1], nu0[j], sigma_D[j], a[j], coef[j], V, C)
    for i in range(n):
        out[i] = np.exp(-tau[i])
    return 0


def table_available() -> bool:
    """True when numba and the coefficient file are both there."""
    if not _HAVE_NUMBA:
        return False
    try:
        load_table()
    except Exception:  # noqa: BLE001
        return False
    return True


def tau_table(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef, seg=None, table=None):
    """``(exp(-tau), status)``; arguments as :func:`tahr.fastlike.voigt.tau_fused`. ``seg``: start indices (and
    the end) of the stretches in which ``wave_tau`` is non-decreasing, default one stretch. Status 1 = some
    line has ``a > A_MAX`` and nothing was computed."""
    n = wave_tau.shape[0]
    seg = np.array([0, n], np.int64) if seg is None else np.asarray(seg, np.int64)
    out = np.empty(n)
    st = _tau_table_kernel(wave_tau, seg, abs_ptr, opz, nu0, sigma_D, a, coef, table or load_table(),
                           np.empty(n), np.empty(n), np.empty((12, 256)), out)
    return out, int(st)


def voigt_H_table(a, x, table=None):
    """H(a, x) for one ``a`` in [0, A_MAX] and any array ``x``, through the code the likelihood runs."""
    if not 0.0 <= a <= A_MAX:
        raise ValueError(f"the table covers 0 <= a <= {A_MAX}; got {a}")
    x = np.asarray(x, np.float64)
    order = np.argsort(-x.ravel(), kind="stable")
    h = np.zeros(x.size)
    _add_line(h, np.ascontiguousarray(x.ravel()[order]), 0.0, 1.0, float(a), 1.0, table or load_table(),
              np.empty((12, 256)))
    out = np.empty(x.size)
    out[order] = h
    return out.reshape(x.shape)


def tau_exact(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef):
    """The same exp(-tau) from scipy's exact ``wofz``, line by line: the reference (slow)."""
    tau = np.zeros(wave_tau.shape[0])
    for k in range(opz.shape[0]):
        nu = C_AS / (wave_tau / opz[k])
        for j in range(int(abs_ptr[k]), int(abs_ptr[k + 1])):
            tau += coef[j] * wofz((nu - nu0[j]) / sigma_D[j] + 1j * a[j]).real
    return np.exp(-tau)
