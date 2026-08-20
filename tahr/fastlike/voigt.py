"""Voigt profile via the exact Faddeeva function (scipy's vectorized C wofz).

``H(a, u) = Re[w(u + i a)]`` — the same H the JAX side approximates with
exojax's Algorithm-916 series (``rewofz``, |z|² < 112) + asymptotic expansion
(``rewofzs2``). wofz is MORE accurate than either branch (relative error
~1e-13 vs ~1e-6), so fastlike-vs-JAX parity tolerance reflects the JAX
approximation error (measured: flux rel. err ~2e-5, |Δ log-like| ~0.1 on the
GTO fit), not a twin defect. Any published comparison should therefore use one
backend consistently.
"""

from __future__ import annotations

import numpy as np
from scipy.special import wofz

__all__ = ["voigt_H"]


def voigt_H(a: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Voigt function H(a, u) = Re[w(u + i·a)], broadcasting like numpy."""
    return wofz(u + 1j * a).real
