"""Broadening models: total Doppler ``b`` per line, from thermal + non-thermal pieces.

Five implementations (the first four cover the legacy package's modes):

- :class:`ThermalBroadening` — shared ``T`` and ``b_other`` (the default mode).
- :class:`GroupedThermalBroadening` — one ``T`` per named ion group, shared ``b_other``.
- :class:`TurbFractionBroadening` — same physics as ``ThermalBroadening`` but sampled
  as ``(b_ref, f_turb)``; the geometry-friendly parametrization for MCMC.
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
    "TurbFractionBroadening",
    "PerIonTotalBroadening",
    "FrozenBroadening",
    "turbfrac_to_T",
    "turbfrac_to_b_turb",
]


def turbfrac_to_T(b_ref, f_turb, ref_mass_amu):
    """Gas temperature (K) implied by ``(b_ref, f_turb)`` at ``ref_mass_amu``.

    Inverse of the :class:`TurbFractionBroadening` parametrization; works on floats
    and numpy/JAX arrays (posterior post-processing).
    """
    return (1.0 - f_turb) * b_ref * b_ref * ref_mass_amu / (THERMAL_B_COEF * THERMAL_B_COEF)


def turbfrac_to_b_turb(b_ref, f_turb):
    """Non-thermal (turbulent) Doppler ``b`` (km/s) implied by ``(b_ref, f_turb)``."""
    return b_ref * f_turb**0.5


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


class TurbFractionBroadening(Broadening):
    """Thermal + turbulent broadening sampled as ``(b_ref, f_turb)``.

    ``b_ref`` is the TOTAL Doppler ``b`` (km/s) of a reference ion mass
    ``ref_mass_amu`` and ``f_turb ∈ (0, 1)`` the turbulent fraction of its
    variance (``f_turb = b_NT² / b_ref²``). Physically identical to
    :class:`ThermalBroadening` — for every line mass ``m``::

        b_line²(m) = b_ref² · (f_turb + (1 − f_turb) · ref_mass_amu / m)

    with derived ``T = (1 − f_turb) · b_ref² · ref_mass_amu / THERMAL_B_COEF²``
    and ``b_NT = b_ref · √f_turb`` (see :func:`turbfrac_to_T` /
    :func:`turbfrac_to_b_turb`).

    Why it exists: with ``(T, b_other)`` a single ion only constrains
    ``b_total² = b_th(T)² + b_other²`` — a curved ridge that runs into the
    prior-box corner where the sigmoid metric is singular (the measured killer
    of sampler mixing; see ``[private notes]`` findings). ``(b_ref, f_turb)``
    makes that direction axis-aligned: ``b_ref`` is what the data constrain,
    ``f_turb`` is a bounded rectangular direction that can be flat without
    railing anything.

    Notes: the implied prior differs from ``ThermalBroadening`` (flat in
    ``b_ref × f_turb`` is NOT log-uniform ``T`` × uniform ``b_NT``), and there
    is no direct ``T`` bound — pick ``ThermalBroadening`` when a hard
    temperature range is scientifically required. ``freeze=("b",)`` freezes the
    whole module (both parameters); ``freeze=("T",)`` has no effect here.
    ``ref_mass_amu`` defaults (in the factory) to the lightest ion in the
    absorber, so ``b_ref`` reads as "the b of the widest line" and its bounds
    take ordinary ``b`` values.
    """

    b_ref_raw: jax.Array
    b_ref_lo: float = eqx.field(static=True)
    b_ref_hi: float = eqx.field(static=True)
    f_turb_raw: jax.Array
    ref_mass_amu: float = eqx.field(static=True)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        b_ref = bounded(self.b_ref_raw, self.b_ref_lo, self.b_ref_hi)
        f = bounded(self.f_turb_raw, 0.0, 1.0)
        return b_ref * jnp.sqrt(f + (1.0 - f) * self.ref_mass_amu / line_mass_amu)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        specs = []
        if include_frozen or "b" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_b_ref", float(self.b_ref_raw),
                float(self.b_ref_lo), float(self.b_ref_hi),
                uses_log=False, kind="absorber", logical_kind="b", freeze_key="b",
                select=lambda p: select_broadening(p).b_ref_raw))
            specs.append(ParamSpec(
                f"{prefix}_f_turb", float(self.f_turb_raw), 0.0, 1.0,
                uses_log=False, kind="absorber", logical_kind="fturb", freeze_key="b",
                select=lambda p: select_broadening(p).f_turb_raw))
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
