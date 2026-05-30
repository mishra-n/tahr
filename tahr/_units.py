"""Astropy-units boundary helper. Imported only by user-facing factory and IO code.

The package's internal contract is plain floats. Any astropy ``Quantity`` that enters
the package crosses through ``_strip_units`` exactly once and never appears again.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u

__all__ = ["_strip_units"]


def _strip_units(value, expected: u.UnitBase) -> float:
    """Return a plain Python float in ``expected`` units.

    Parameters
    ----------
    value : float, int, np.floating, or astropy.units.Quantity
        Quantities are converted to ``expected`` units. Plain numbers are assumed to already
        be in ``expected`` units and are returned as ``float``.
    expected : astropy.units.UnitBase
        The unit ``value`` is expected to be in (or convertible to).

    Returns
    -------
    float
        ``value`` as a Python float in ``expected`` units.

    Raises
    ------
    TypeError
        If ``value`` is neither a number nor an astropy Quantity.
    """
    if hasattr(value, "to") and hasattr(value, "unit"):
        return float(value.to(expected).value)
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    raise TypeError(f"Cannot interpret {value!r} as a {expected} value")
