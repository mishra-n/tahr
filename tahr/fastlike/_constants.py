"""Physical constants for the fork-safe twin — computed EXACTLY as
``tahr._constants`` does (same astropy expressions), but importable without
touching the tahr package (whose ``__init__`` imports jax). A cross-check test
in ``tahr/tests/test_fastlike.py`` asserts bit-equality with ``tahr._constants``.
"""

from __future__ import annotations

import numpy as np
from astropy import constants as const
from astropy import units as u

C_KMS: float = float(const.c.to(u.km / u.s).value)
C_AS: float = float(const.c.to(u.angstrom / u.s).value)
PREFACTOR_TAU_CM2_HZ: float = float(
    (np.pi * const.e.gauss**2 / (const.m_e * const.c)).cgs.value
)
THERMAL_B_COEF: float = float(
    np.sqrt(2.0 * const.k_B.cgs.value / const.u.cgs.value) * 1e-5
)
SQRT_PI: float = float(np.sqrt(np.pi))

__all__ = ["C_KMS", "C_AS", "PREFACTOR_TAU_CM2_HZ", "THERMAL_B_COEF", "SQRT_PI"]
