"""Voigt profile for the twin: exact Faddeeva (scipy wofz) or a Numba port of
exojax's Algorithm-916 (the SAME series the JAX side evaluates).

Backends
--------
- ``wofz`` — ``H(a, u) = Re[w(u + i a)]`` via scipy's vectorized C wofz. Exact
  (~1e-13); the reference. Parity vs the JAX model then reflects the JAX side's
  rewofz series error (~1e-6 flux-level).
- ``numba`` — a ``@njit(cache=True)`` port of exojax
  ``rewofz``/``rewofzs2`` (Zaghloul & Ali Algorithm 916, a=0.5, ncut=27;
  asymptotic beyond |z|² = 112 — the identical branch rule the JAX model uses),
  with two classic restructurings that make it fast WITHOUT changing the math:
  per-LINE constants are hoisted (the a-dependent Σ₁ prefactor and the
  1/(a_n²+a²) array), and ``exp(-(a_n±x)²) = e^{-a_n²}·e^{-x²}·e^{∓nx}`` turns
  the 54 exponentials per point into two (powers of ``e^{-x}`` accumulate
  multiplicatively; |x| ≤ √112 keeps every intermediate finite in float64).
  Because it is the same series as JAX, twin↔JAX parity TIGHTENS to ~1e-12.

Selection: env ``TAHR_FASTLIKE_VOIGT=wofz|numba|auto`` (default ``auto`` =
numba when it imports AND a startup self-check against wofz passes to ≤2e-6
relative over the used (a, u) domain — the asymptotic branch's designed ~1e-6
accuracy dominates that number; wofz otherwise).
"""

from __future__ import annotations

import os

import numpy as np
from scipy.special import wofz

__all__ = ["voigt_H", "voigt_backend"]

_Z2_CUT = 112.0
_SQRT_PI = float(np.sqrt(np.pi))
_AN = 0.5 * np.arange(1, 28)                     # a_n = n/2, n = 1..27
_A2N2 = _AN * _AN                                # a_n²
_EXP_A2N2 = np.exp(-_A2N2)                       # e^{-a_n²}
_S1_NUM = np.exp(-_A2N2[:8])                     # Σ₁ numerators (ncut=8)
_S1_DEN = _A2N2[:8]                              # k²/4


def _voigt_wofz(a_row: np.ndarray, u: np.ndarray) -> np.ndarray:
    return wofz(u + 1j * a_row[None, :]).real


_voigt_numba = None
try:  # pragma: no cover - exercised via the backend tests
    from numba import njit

    @njit(cache=True)
    def _erfcx_scalar(x):
        # Shepherd & Laframboise (1981) — the exact exojax.special.erfcx port
        a = abs(x)
        q = (-a * (a - 2.0) / (a + 2.0)
             - 2.0 * ((a - 2.0) / (a + 2.0) + 1.0) + a) / (a + 2.0) \
            + (a - 2.0) / (a + 2.0)
        p = 5.92470169e-5
        for c in (1.61224554e-4, -3.46481771e-4, -1.39681227e-3, 1.20588380e-3,
                  8.69014394e-3, -8.01387429e-3, -5.42122945e-2, 1.64048523e-1,
                  -1.66031078e-1, -9.27637145e-2, 2.76978403e-1):
            p = p * q + c
        q2 = (p + 1.0) / (1.0 + 2.0 * a)
        d = (p + 1.0) - q2 * (1.0 + 2.0 * a)
        f = 0.5 * d / (a + 0.5) + q2
        if x >= 0.0:
            return f
        return 2.0 * np.exp(x * x) - f

    @njit(cache=True)
    def _voigt916_kernel(a_row, u, exp_a2n2, a2n2, s1_num, s1_den, out):
        m, nl = u.shape
        inv_den = np.empty(27)
        for j in range(nl):
            y = a_row[j]
            y2 = y * y
            # per-line constants (hoisted out of the pixel loop)
            for n in range(27):
                inv_den[n] = exp_a2n2[n] / (a2n2[n] + y2)
            s1y = 0.0
            for k in range(8):
                s1y += s1_num[k] / (s1_den[k] + y2)
            erfcx_y = _erfcx_scalar(y)
            for i in range(m):
                x = u[i, j]
                z2 = x * x + y2
                if z2 < _Z2_CUT:
                    xy = x * y
                    exx = np.exp(-x * x)
                    # x·sin(xy)/π · sinc(xy/π), sinc(t)=sin(πt)/(πt)
                    if xy == 0.0:
                        sinc_term = x * xy / np.pi          # limit: x·xy/π
                    else:
                        sx = np.sin(xy)
                        sinc_term = x * sx * sx / (np.pi * xy)
                    f = exx * (erfcx_y * np.cos(2.0 * xy) + sinc_term)
                    # Σ₂+Σ₃ via e^{-(a_n±x)²} = e^{-a_n²}·exx·e^{∓nx}
                    t = np.exp(-x)
                    tinv = 1.0 / t
                    p = 1.0
                    q = 1.0
                    sigma23 = 0.0
                    for n in range(27):
                        p *= t
                        q *= tinv
                        sigma23 += inv_den[n] * (p + q)
                    sigma23 *= exx
                    out[i, j] = f + y / np.pi * (-np.cos(2.0 * xy) * exx * s1y
                                                 + 0.5 * sigma23)
                else:
                    # asymptotic (Zaghloul 2018), |z|² ≥ 112 — same rule as JAX
                    z = complex(x, y)
                    az = 1.0 / (2.0 * z * z)
                    qz = 1j / (z * _SQRT_PI) * (1.0 + az * (1.0 + az * (3.0 + az * 15.0)))
                    out[i, j] = qz.real
        return out

    def _voigt_numba(a_row: np.ndarray, u: np.ndarray) -> np.ndarray:
        out = np.empty_like(u)
        _voigt916_kernel(np.ascontiguousarray(a_row, np.float64),
                         np.ascontiguousarray(u, np.float64),
                         _EXP_A2N2, _A2N2, _S1_NUM, _S1_DEN, out)
        return out

except Exception:  # pragma: no cover - numba genuinely unavailable
    _voigt_numba = None


def _self_check(rtol: float = 2e-6) -> bool:
    """numba-916 vs exact wofz over the used (a, u) domain (incl. the branch
    boundary). The asymptotic branch is designed for ~1e-6 accuracy — the JAX
    model shares that error exactly."""
    if _voigt_numba is None:
        return False
    a = np.array([1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 2.0])
    u = np.concatenate([np.linspace(-40.0, 40.0, 801),
                        np.linspace(10.0, 11.2, 101)])   # straddle z²=112
    U = np.repeat(u[:, None], a.shape[0], axis=1)
    try:
        got = _voigt_numba(a, U)
    except Exception:
        return False
    ref = _voigt_wofz(a, U)
    return bool(np.all(np.abs(got - ref) <= rtol * np.abs(ref) + 1e-300))


_mode = os.environ.get("TAHR_FASTLIKE_VOIGT", "auto").lower()
if _mode == "numba":
    if _voigt_numba is None:
        raise ImportError("TAHR_FASTLIKE_VOIGT=numba but numba is unavailable")
    _IMPL, _BACKEND = _voigt_numba, "numba"
elif _mode == "wofz":
    _IMPL, _BACKEND = _voigt_wofz, "wofz"
else:                                             # auto
    if _self_check():
        _IMPL, _BACKEND = _voigt_numba, "numba"
    else:
        _IMPL, _BACKEND = _voigt_wofz, "wofz"


def voigt_backend() -> str:
    """Which Voigt implementation the twin is using ('numba' or 'wofz')."""
    return _BACKEND


def voigt_H(a: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Voigt function H(a, u); ``a`` broadcasts as (1, n_lines) or (n_lines,)
    against ``u`` of shape (m, n_lines)."""
    a_row = np.ravel(np.asarray(a, np.float64))
    u = np.asarray(u, np.float64)
    return _IMPL(a_row, u)
