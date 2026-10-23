"""Physical constants for tahr, as plain Python floats in CGS.

All values are evaluated once from astropy at import time and frozen. No
``astropy.units.Quantity`` ever leaves this module; downstream code consumes
plain ``float`` values only.
"""

from __future__ import annotations

import numpy as np
from astropy import constants as const
from astropy import units as u

C_KMS: float = float(const.c.to(u.km / u.s).value)
"""Speed of light in km/s."""

C_AS: float = float(const.c.to(u.angstrom / u.s).value)
"""Speed of light in Å/s."""

PREFACTOR_TAU_CM2_HZ: float = float(
    (np.pi * const.e.gauss**2 / (const.m_e * const.c)).cgs.value
)
"""Voigt prefactor ``π e^2 / (m_e c)`` in CGS (cm^2 · Hz).

Numerically ≈ 0.02654 cm^2·Hz. Multiplied by ``N · f / (sqrt(pi) · σ_D) · H(a, u)`` to give
optical depth.
"""

THERMAL_B_COEF: float = float(
    np.sqrt(2.0 * const.k_B.cgs.value / const.u.cgs.value) * 1e-5
)
"""Thermal Doppler coefficient: ``b_thermal[km/s] = THERMAL_B_COEF * sqrt(T[K] / mass_amu)``.

Equals ``sqrt(2 k_B / m_u)`` in CGS (cm/s) converted to km/s. Numerically ≈ 0.12849.
"""

SQRT_PI: float = float(np.sqrt(np.pi))
"""``sqrt(pi)``, precomputed."""

KPC_CM: float = float((1.0 * u.kpc).to(u.cm).value)
"""One kiloparsec in cm (≈ 3.0857e21), for cloud sizes ``L = N_H / n_H``."""

M_P_G: float = float(const.m_p.cgs.value)
"""Proton mass in g."""

M_SUN_G: float = float(const.M_sun.cgs.value)
"""Solar mass in g."""

K_B_ERG_K: float = float(const.k_B.cgs.value)
"""Boltzmann constant in erg/K."""

__all__ = [
    "C_KMS",
    "C_AS",
    "PREFACTOR_TAU_CM2_HZ",
    "THERMAL_B_COEF",
    "SQRT_PI",
    "KPC_CM",
    "M_P_G",
    "M_SUN_G",
    "K_B_ERG_K",
]
