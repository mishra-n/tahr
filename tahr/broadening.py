"""Broadening models: total Doppler ``b`` per line, from thermal + non-thermal pieces.

Four implementations covering the legacy package's modes:

- :class:`ThermalBroadening` — shared ``T`` and ``b_other`` (the default mode).
- :class:`GroupedThermalBroadening` — one ``T`` per named ion group, shared ``b_other``.
- :class:`PerIonTotalBroadening` — one total ``b`` per ion, no thermal decomposition.
- :class:`FrozenBroadening` — a single Python float, fully untrainable.

All subclasses expose ``b_per_line(line_mass_amu, line_ion_idx) → (n_lines,)`` in km/s.

Bounds for parameters that map one-per-ion or one-per-group are stored as Python tuples
(``tuple[float, ...]``) on static fields. equinox 0.13 warns when numpy arrays are
assigned to static fields, so tuples are the correct hashable container here.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ._constants import THERMAL_B_COEF
from ._params import ParamSpec
from .bijectors import bounded, log_bounded

__all__ = [
    "Broadening",
    "ThermalBroadening",
    "GroupedThermalBroadening",
    "PerIonTotalBroadening",
    "FrozenBroadening",
]


class Broadening(eqx.Module):
    """Base class for all broadening modules.

    Subclasses must implement :meth:`b_per_line`, which returns the total Doppler ``b``
    in km/s for each line, given each line's atomic mass (amu) and ion-index in the
    parent absorber's ion table.
    """

    def b_per_line(
        self, line_mass_amu: jax.Array, line_ion_idx: jax.Array
    ) -> jax.Array:  # pragma: no cover (abstract)
        raise NotImplementedError

    def param_specs(
        self, *, prefix, frozen, distinct_ions, select_broadening, include_frozen=False
    ):  # pragma: no cover (abstract)
        """Return :class:`~tahr._params.ParamSpec` for this broadening's free params.

        ``prefix`` is ``f"absorber_{i}"``; ``select_broadening(pipeline)`` resolves to
        this broadening module (composed with each field accessor to build the
        per-leaf ``select``). ``include_frozen=True`` also emits frozen params
        (tagged with ``freeze_key``) for the fit's freeze mask.
        """
        raise NotImplementedError


class ThermalBroadening(Broadening):
    """Shared temperature ``T`` and non-thermal ``b_other`` across all ions.

    ``b_total[line] = sqrt(b_thermal(T, mass[line])**2 + b_other**2)``.
    """

    T_raw: jax.Array
    T_lo: float = eqx.field(static=True)
    T_hi: float = eqx.field(static=True)
    b_other_raw: jax.Array
    b_other_lo: float = eqx.field(static=True)
    b_other_hi: float = eqx.field(static=True)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        T = log_bounded(self.T_raw, self.T_lo, self.T_hi)
        b_other = bounded(self.b_other_raw, self.b_other_lo, self.b_other_hi)
        b_th = THERMAL_B_COEF * jnp.sqrt(T / line_mass_amu)
        return jnp.sqrt(b_th * b_th + b_other * b_other)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        specs = []
        if include_frozen or "T" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_T", float(self.T_raw), float(self.T_lo), float(self.T_hi),
                uses_log=True, kind="absorber", logical_kind="T", freeze_key="T",
                select=lambda p: select_broadening(p).T_raw))
        if include_frozen or "b" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_b_other", float(self.b_other_raw),
                float(self.b_other_lo), float(self.b_other_hi),
                uses_log=False, kind="absorber", logical_kind="b", freeze_key="b",
                select=lambda p: select_broadening(p).b_other_raw))
        return specs


class GroupedThermalBroadening(Broadening):
    """One temperature per named ion group; shared non-thermal ``b_other``.

    A group is a set of ions (referenced by their index in the parent absorber's ion
    table) that share a common gas temperature. ``ion_to_group_idx[ion_idx]`` gives
    the group index for each ion.
    """

    T_raw_per_group: jax.Array
    T_lo_per_group: tuple = eqx.field(static=True)
    T_hi_per_group: tuple = eqx.field(static=True)
    b_other_raw: jax.Array
    b_other_lo: float = eqx.field(static=True)
    b_other_hi: float = eqx.field(static=True)
    ion_to_group_idx: tuple = eqx.field(static=True)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        T_lo = jnp.asarray(self.T_lo_per_group)
        T_hi = jnp.asarray(self.T_hi_per_group)
        idx = jnp.asarray(self.ion_to_group_idx)
        T_grp = log_bounded(self.T_raw_per_group, T_lo, T_hi)
        T_per_ion = T_grp[idx]
        T = T_per_ion[line_ion_idx]
        b_other = bounded(self.b_other_raw, self.b_other_lo, self.b_other_hi)
        b_th = THERMAL_B_COEF * jnp.sqrt(T / line_mass_amu)
        return jnp.sqrt(b_th * b_th + b_other * b_other)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        specs = []
        if include_frozen or "T" not in frozen:
            for k in range(len(self.T_raw_per_group)):
                specs.append(ParamSpec(
                    f"{prefix}_T_group{k}", float(self.T_raw_per_group[k]),
                    float(self.T_lo_per_group[k]), float(self.T_hi_per_group[k]),
                    uses_log=True, kind="absorber", logical_kind="T", freeze_key="T",
                    select=lambda p: select_broadening(p).T_raw_per_group))
        if include_frozen or "b" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_b_other", float(self.b_other_raw),
                float(self.b_other_lo), float(self.b_other_hi),
                uses_log=False, kind="absorber", logical_kind="b", freeze_key="b",
                select=lambda p: select_broadening(p).b_other_raw))
        return specs


class PerIonTotalBroadening(Broadening):
    """One total ``b`` per ion; no thermal decomposition, no shared ``b_other``."""

    b_raw_per_ion: jax.Array
    b_lo_per_ion: tuple = eqx.field(static=True)
    b_hi_per_ion: tuple = eqx.field(static=True)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        b = bounded(
            self.b_raw_per_ion, jnp.asarray(self.b_lo_per_ion), jnp.asarray(self.b_hi_per_ion)
        )
        return b[line_ion_idx]

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        specs = []
        if include_frozen or "b" not in frozen:
            for k, ion in enumerate(distinct_ions):
                specs.append(ParamSpec(
                    f"{prefix}_b_{ion}", float(self.b_raw_per_ion[k]),
                    float(self.b_lo_per_ion[k]), float(self.b_hi_per_ion[k]),
                    uses_log=False, kind="absorber", logical_kind="b", freeze_key="b",
                    select=lambda p: select_broadening(p).b_raw_per_ion))
        return specs


class FrozenBroadening(Broadening):
    """A single fixed ``b`` for every line. Used for LLS contaminants."""

    b_kms: float = eqx.field(static=True)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        return jnp.full(line_mass_amu.shape, self.b_kms)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        return []  # no free parameters
