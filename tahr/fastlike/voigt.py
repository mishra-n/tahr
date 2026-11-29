"""Voigt profile for the twin: exact Faddeeva (scipy wofz) or a Numba port of
the Algorithm-916 series of ``tahr._faddeeva`` (the SAME series the JAX side evaluates).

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

__all__ = ["voigt_H", "voigt_backend", "tau_fused", "tau_reference", "fused_tau_available"]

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


# ---------------------------------------------------------------------------------------
# Fused optical depth: every line of every absorber in ONE numba call per evaluation
#
# ``tau_fused`` returns exp(-tau) on the eval pixels, tau = sum over absorbers k and their
# lines j of coef_j * H(a_j, u_ij), u_ij = (C/(lambda_i/opz_k) - nu0_j)/sigma_D_j -- the
# SAME per-element expressions as NumpyLogPosterior._absorption with the numba backend,
# without its (n_px x n_lines) temporaries (u, H, coef*H) and separate sum/exp passes.
# Per line, H is evaluated in two passes:
#
# 1. branch-free over all pixels: the asymptotic value (Zaghloul 2018, the per-line kernel's
#    else-branch) written in REAL arithmetic,
#        Re[i/(sqrt(pi) z) (1 + az(1 + az(3 + 15 az)))] = (y Pr - x Pi) / (sqrt(pi) |z|^2),
#    az = 1/(2 z^2), added only where NOT (|z|^2 < 112) -- the per-line kernel's predicate on
#    the same x, so NaN propagates exactly as before;
# 2. the inner series (the per-line kernel's if-branch, verbatim) where |z|^2 < 112. With
#    monotone wavelengths, x is monotone in the pixel index (every step is a correctly
#    rounded monotone operation), so that set is one contiguous range found by bisection;
#    otherwise (wave offsets breaking monotonicity) a full scan.
#
# error_model="numpy" drops numba's per-division zero checks; no fastmath (strict IEEE).
# Differences from the per-line kernel are rounding only: the real-arithmetic asymptotic branch,
# the per-absorber accumulation order over lines, and libm exp vs numpy's exp (measured
# |d exp(-tau)| <= ~4e-16). The per-line kernel stays the reference and the fallback (no numba,
# TAHR_FASTLIKE_VOIGT=wofz, or a failed self-check).
# ---------------------------------------------------------------------------------------
_tau_fused_kernel = None
try:  # pragma: no cover - exercised via the fused-kernel tests
    from numba import njit as _njit

    from ._constants import C_AS as _C_AS

    @_njit(cache=True, inline="always", error_model="numpy")
    def _h_inner(x, y, erfcx_y, inv_den, s1y):
        # the |z|^2 < 112 branch of _voigt916_kernel, verbatim
        xy = x * y
        exx = np.exp(-x * x)
        if xy == 0.0:
            sinc_term = x * xy / np.pi
        else:
            sx = np.sin(xy)
            sinc_term = x * sx * sx / (np.pi * xy)
        f = exx * (erfcx_y * np.cos(2.0 * xy) + sinc_term)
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
        return f + y / np.pi * (-np.cos(2.0 * xy) * exx * s1y + 0.5 * sigma23)

    @_njit(cache=True, error_model="numpy")
    def _inner_range(nu, n0, sd, y2):
        """[i0, i1) = {i : x_i*x_i + y2 < 112}, x_i = (nu_i - n0)/sd, for nu
        NON-INCREASING in i (wavelength increasing): the predicate is F..F T..T where
        x > 0 and T..T F..F where x <= 0, so three bisections find it exactly."""
        n = nu.shape[0]
        lo, hi = 0, n                       # c = first i with x_i <= 0
        while lo < hi:
            mid = (lo + hi) // 2
            if (nu[mid] - n0) / sd <= 0.0:
                hi = mid
            else:
                lo = mid + 1
        c = lo
        lo, hi = 0, c                       # first i in [0, c) where the predicate holds
        while lo < hi:
            mid = (lo + hi) // 2
            xm = (nu[mid] - n0) / sd
            if xm * xm + y2 < _Z2_CUT:
                hi = mid
            else:
                lo = mid + 1
        i0 = lo
        lo, hi = c, n                       # first i in [c, n) where it fails
        while lo < hi:
            mid = (lo + hi) // 2
            xm = (nu[mid] - n0) / sd
            if xm * xm + y2 < _Z2_CUT:
                lo = mid + 1
            else:
                hi = mid
        return i0, lo

    @_njit(cache=True, error_model="numpy")
    def _tau_fused_kernel(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef, monotone,
                          exp_a2n2, a2n2, s1_num, s1_den, out):
        n = wave_tau.shape[0]
        tau_k = np.empty(n)
        nu = np.empty(n)
        inv_den = np.empty(27)
        for i in range(n):
            out[i] = 0.0                    # tau, exponentiated in place at the end
        for k in range(opz.shape[0]):
            o = opz[k]
            for i in range(n):
                nu[i] = _C_AS / (wave_tau[i] / o)
                tau_k[i] = 0.0
            for j in range(abs_ptr[k], abs_ptr[k + 1]):
                y = a[j]
                y2 = y * y
                n0 = nu0[j]
                sd = sigma_D[j]
                c = coef[j]
                # pass 1: asymptotic branch everywhere, kept where NOT (|z|^2 < 112)
                for i in range(n):
                    x = (nu[i] - n0) / sd
                    x2 = x * x
                    r2 = x2 + y2
                    inv = 1.0 / r2
                    inv2 = inv * inv
                    azr = 0.5 * (x2 - y2) * inv2
                    azi = -(x * y) * inv2
                    p1r = 3.0 + 15.0 * azr
                    p1i = 15.0 * azi
                    p2r = 1.0 + (azr * p1r - azi * p1i)
                    p2i = azr * p1i + azi * p1r
                    pr = 1.0 + (azr * p2r - azi * p2i)
                    pi_ = azr * p2i + azi * p2r
                    h = (y * pr - x * pi_) * inv / _SQRT_PI
                    tau_k[i] += c * h if not (r2 < _Z2_CUT) else 0.0
                # pass 2: inner series where |z|^2 < 112 (per-line constants hoisted)
                for m in range(27):
                    inv_den[m] = exp_a2n2[m] / (a2n2[m] + y2)
                s1y = 0.0
                for m in range(8):
                    s1y += s1_num[m] / (s1_den[m] + y2)
                erfcx_y = _erfcx_scalar(y)
                if monotone:
                    i0, i1 = _inner_range(nu, n0, sd, y2)
                else:
                    i0, i1 = 0, n
                for i in range(i0, i1):
                    x = (nu[i] - n0) / sd
                    if x * x + y2 < _Z2_CUT:
                        tau_k[i] += c * _h_inner(x, y, erfcx_y, inv_den, s1y)
            for i in range(n):
                out[i] += tau_k[i]
        for i in range(n):
            out[i] = np.exp(-out[i])
        return out

except Exception:  # pragma: no cover - numba genuinely unavailable
    _tau_fused_kernel = None


def tau_fused(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef, monotone):
    """exp(-tau) on ``wave_tau`` for lines grouped by absorber (``abs_ptr``: CSR offsets,
    one ``opz`` per absorber); ``monotone`` = ``wave_tau`` is non-decreasing. Requires
    :func:`fused_tau_available`."""
    out = np.empty(wave_tau.shape[0])
    _tau_fused_kernel(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef, bool(monotone),
                      _EXP_A2N2, _A2N2, _S1_NUM, _S1_DEN, out)
    return out


def tau_reference(wave_tau, abs_ptr, opz, nu0, sigma_D, a, coef):
    """The same quantity the way ``NumpyLogPosterior._absorption`` computes it with the
    selected backend: (n_px x n_lines) u and H per absorber, ``.sum(axis=1)``, ``np.exp``."""
    from ._constants import C_AS
    tau = np.zeros(wave_tau.shape[0])
    for k in range(opz.shape[0]):
        sl = slice(int(abs_ptr[k]), int(abs_ptr[k + 1]))
        nu_rest = C_AS / (wave_tau / opz[k])
        u = (nu_rest[:, None] - nu0[None, sl]) / sigma_D[None, sl]
        tau += (coef[None, sl] * voigt_H(a[None, sl], u)).sum(axis=1)
    return np.exp(-tau)


# Deviation allowed between the fused kernel and the reference on the self-check's O(1)
# exp(-tau) values: rounding is ~4e-16, a real error (wrong branch / missed range) is >1e-7.
FUSED_TAU_ATOL = 1e-12
_FUSED_OK = None


def _fused_self_check(atol=FUSED_TAU_ATOL):
    """Fused kernel vs :func:`tau_reference` (old numba kernel) on synthetic absorbers
    spanning a = 1e-6..2 and the |z|^2 = 112 boundary, damped cores included; and the
    bisection vs the full scan, which must agree BITWISE (same per-pixel operations)."""
    rng = np.random.default_rng(0)
    wave = np.linspace(1200.0, 1232.0, 6001)
    n_abs, per = 4, (1, 3, 2, 5)
    ptr = np.concatenate([[0], np.cumsum(per)]).astype(np.int64)
    nl = int(ptr[-1])
    opz = 1.0 + rng.uniform(-3e-4, 3e-4, n_abs)
    lam0 = rng.uniform(1203.0, 1229.0, nl)
    lam0[0] = 1215.67
    nu0 = 2.99792458e18 / lam0
    b = rng.uniform(2.0, 60.0, nl)
    sigma_D = b * nu0 / 2.99792458e5
    a = np.exp(rng.uniform(np.log(1e-6), np.log(2.0), nl))
    coef = 10.0 ** rng.uniform(-4.0, 1.0, nl)
    a[0], coef[0] = 5e-3, 3e3                         # damped core: tau ~ 3e3 at line centre
    try:
        got = tau_fused(wave, ptr, opz, nu0, sigma_D, a, coef, True)
        scan = tau_fused(wave, ptr, opz, nu0, sigma_D, a, coef, False)
        ref = tau_reference(wave, ptr, opz, nu0, sigma_D, a, coef)
    except Exception:                                 # noqa: BLE001
        return False
    return bool(np.array_equal(got, scan) and np.all(np.isfinite(got))
                and np.max(np.abs(got - ref)) <= atol)


def fused_tau_available() -> bool:
    """True when the fused kernel can serve the twin: numba backend selected (not wofz,
    numba imports) and the one-time self-check above passes (cached per process)."""
    global _FUSED_OK
    if _FUSED_OK is None:
        _FUSED_OK = bool(_BACKEND == "numba" and _tau_fused_kernel is not None
                         and _fused_self_check())
    return _FUSED_OK
