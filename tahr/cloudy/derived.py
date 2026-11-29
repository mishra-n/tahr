"""Derived cloud quantities from (log N_H, log n_H, log T) and small cosmology helpers.

All inputs and outputs are log10 unless stated; arrays broadcast. Conventions follow the
predecessor code so results stay comparable with earlier work:

* cloud length ``L = N_H / n_H`` (plane-parallel slab, in kpc);
* cloud mass ``M = m_p N_H^3 / n_H^2`` (a cube of side ``L`` at density ``n_H``; no helium,
  no geometric factors -- the legacy definition);
* Jeans length ``L_J = sqrt(15 k_B T / (4 pi G mu m_p^2 n_H))`` with ``mu = 0.6``;
* thermal pressure ``P/k = n_H T`` (hydrogen only; the electron/helium contribution is a
  factor ~2 that cancels in comparisons between phases);
* ionization parameter ``U = phi(z) / (n_H c)`` at 1 Ryd, so ``log U + log n_H = log(phi/c)``
  depends on the UVB and redshift only. :func:`log_phi_over_c` reads it off a grid's own
  ``logU`` extra (Cloudy's value), so conversions agree with the ``<label>_logU`` derived
  quantity of a Cloudy posterior.
"""

from __future__ import annotations

import math

import numpy as np

from tahr._constants import K_B_ERG_K, KPC_CM, M_P_G, M_SUN_G

__all__ = [
    "LOG_KPC_CM",
    "log_length_kpc",
    "log_mass_msun",
    "log_jeans_length_kpc",
    "log_pressure_k",
    "log_sum10",
    "rvir_bryan_norman_kpc",
    "log_phi_over_c",
    "logU_from_lognH",
    "lognH_from_logU",
]

LOG_KPC_CM = math.log10(KPC_CM)
_G_CGS = 6.67430e-8
_LOG_MP_OVER_MSUN = math.log10(M_P_G / M_SUN_G)


def log_length_kpc(logNH: np.ndarray, lognH: np.ndarray) -> np.ndarray:
    """``log10(L / kpc)`` for ``L = N_H / n_H``."""
    return np.asarray(logNH) - np.asarray(lognH) - LOG_KPC_CM


def log_mass_msun(logNH: np.ndarray, lognH: np.ndarray) -> np.ndarray:
    """``log10(M / M_sun)`` for ``M = m_p N_H^3 / n_H^2`` (the predecessor code's convention)."""
    return 3.0 * np.asarray(logNH) - 2.0 * np.asarray(lognH) + _LOG_MP_OVER_MSUN


def log_jeans_length_kpc(logT: np.ndarray, lognH: np.ndarray, *, mu: float = 0.6) -> np.ndarray:
    """``log10(L_J / kpc)`` with ``L_J = sqrt(15 k T / (4 pi G mu m_p^2 n_H))``."""
    const = 15.0 * K_B_ERG_K / (4.0 * math.pi * _G_CGS * mu * M_P_G**2)
    return 0.5 * (math.log10(const) + np.asarray(logT) - np.asarray(lognH)) - LOG_KPC_CM


def log_pressure_k(lognH: np.ndarray, logT: np.ndarray) -> np.ndarray:
    """``log10(P/k) = log n_H + log T`` [K cm^-3]."""
    return np.asarray(lognH) + np.asarray(logT)


def log_sum10(arrays, axis: int = 0) -> np.ndarray:
    """``log10(sum_i 10**a_i)`` computed stably; ``arrays`` stacked along ``axis``."""
    a = np.asarray(arrays, dtype=float)
    m = np.nanmax(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(10.0 ** (a - m), axis=axis)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis=axis) + np.log10(s)


def rvir_bryan_norman_kpc(log_mvir: float, z: float, *, H0: float = 70.0, Om: float = 0.3) -> float:
    """Virial radius (kpc) for the Bryan & Norman (1998) overdensity at redshift ``z``."""
    Ol = 1.0 - Om
    H0_cgs = H0 * 1e5 / (1e3 * KPC_CM)
    E2 = Om * (1.0 + z) ** 3 + Ol
    rho_crit_z = 3.0 * H0_cgs**2 / (8.0 * math.pi * _G_CGS) * E2
    omega_m_z = Om * (1.0 + z) ** 3 / E2
    x = omega_m_z - 1.0
    delta_c = 18.0 * math.pi**2 + 82.0 * x - 39.0 * x**2
    m_g = 10.0**log_mvir * M_SUN_G
    return (3.0 * m_g / (4.0 * math.pi * delta_c * rho_crit_z)) ** (1.0 / 3.0) / KPC_CM


def log_phi_over_c(grid, z, *, tol: float = 0.005, max_spread: float = 0.01) -> np.ndarray:
    """``log10(phi / c)`` [cm^-3] of the grid's UVB at redshift ``z`` (scalar or array).

    ``phi`` is the H-ionizing photon flux, so ``log U = log(phi/c) - log n_H``. Taken from the
    grid's ``logU`` extra as ``logU + lognH`` at each ``z`` node (median over the other axes,
    which must agree to ``max_spread`` dex), then linear in ``z`` between nodes -- the same
    interpolation :meth:`IonGrid.select_z` applies to ``logU``. ``z`` outside the axis (beyond
    ``tol``) raises; a grid without a ``z`` axis must have ``meta['z']`` within ``tol``.
    """
    if "logU" not in grid.extras or "lognH" not in grid.axes:
        raise KeyError("grid needs a 'logU' extra and a 'lognH' axis")
    s = np.asarray(grid.extras["logU"], dtype=float) + grid._broadcast_axis("lognH")
    zq = np.asarray(z, dtype=float)
    if "z" in grid.axes:
        zax = grid.axes["z"]
        s = np.moveaxis(s, grid.axis_names.index("z"), 0).reshape(zax.size, -1)
    else:
        zg = grid.meta.get("z")
        if zg is None:
            raise ValueError("grid has no z axis and no meta['z']")
        zax, s = np.array([float(zg)]), s.reshape(1, -1)
    nodes = np.empty(zax.size)
    for i, row in enumerate(s):
        v = row[np.isfinite(row)]
        if v.size == 0:
            raise ValueError(f"no finite logU at z={zax[i]}")
        nodes[i] = np.median(v)
        if np.ptp(v) > max_spread:
            raise ValueError(f"logU + lognH spans {np.ptp(v):.3f} dex at z={zax[i]}: the grid's U is not phi/(n_H c)")
    if np.any(zq < zax[0] - tol) or np.any(zq > zax[-1] + tol):
        raise ValueError(f"z={zq} is outside the grid z range [{zax[0]}, {zax[-1]}] (tol {tol})")
    if zax.size == 1:
        return np.full(zq.shape, nodes[0])
    return np.interp(np.clip(zq, zax[0], zax[-1]), zax, nodes)


def logU_from_lognH(lognH, z, grid) -> np.ndarray:
    """``log U = log(phi(z)/c) - log n_H`` with the grid's UVB (see :func:`log_phi_over_c`)."""
    return log_phi_over_c(grid, z) - np.asarray(lognH, dtype=float)


def lognH_from_logU(logU, z, grid) -> np.ndarray:
    """Inverse of :func:`logU_from_lognH`."""
    return log_phi_over_c(grid, z) - np.asarray(logU, dtype=float)
