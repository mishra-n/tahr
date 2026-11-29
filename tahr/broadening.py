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
from .bijectors import bounded, bounded_inv, log_bounded

__all__ = [
    "Broadening",
    "ThermalBroadening",
    "GroupedThermalBroadening",
    "TurbFractionBroadening",
    "PerIonTotalBroadening",
    "FrozenBroadening",
    "turbfrac_to_T",
    "turbfrac_to_b_turb",
    "physical_to_turbfrac_box",
    "pipeline_to_turbfrac",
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


def physical_to_turbfrac_box(T_bounds, b_NT_bounds, ref_mass_amu):
    """Smallest ``(b_ref, f_turb)`` box enclosing a ``(T, b_NT)`` rectangle.

    Returns ``((b_ref_lo, b_ref_hi), (f_turb_lo, f_turb_hi))``.

    ``b_ref² = C²T/m + b_NT²`` is monotone increasing in both arguments, so it is
    bracketed by the corner values. ``f = b_NT²/b_ref²`` is largest at
    ``(b_NT_hi, b_ref_lo)`` and smallest at ``(b_NT_lo, b_ref_hi)``.

    The result is a strict ENCLOSURE, not an equivalent: those corners are not
    jointly attainable, so the box is larger than the rectangle (typically 17-57%
    of it is live). A box cannot represent the rectangle exactly — in
    ``(b_th, b_NT)`` Cartesian coordinates the target is a rectangle while
    ``(b_ref, f_turb)`` is polar. Bounds get the enclosure; the exact edge is the
    job of ``PriorSpec(broadening=...)``, which is zero outside the rectangle.
    """
    T_lo, T_hi = float(T_bounds[0]), float(T_bounds[1])
    b_lo, b_hi = float(b_NT_bounds[0]), float(b_NT_bounds[1])
    m = float(ref_mass_amu)
    if not T_lo < T_hi:
        raise ValueError(f"T bounds must satisfy lo < hi, got ({T_lo}, {T_hi})")
    if not b_lo < b_hi:
        raise ValueError(f"b_NT bounds must satisfy lo < hi, got ({b_lo}, {b_hi})")
    if T_lo < 0.0 or b_lo < 0.0:
        raise ValueError(f"T and b_NT bounds must be >= 0, got T_lo={T_lo}, b_NT_lo={b_lo}")
    c2 = THERMAL_B_COEF * THERMAL_B_COEF
    b_ref_lo = (c2 * T_lo / m + b_lo * b_lo) ** 0.5
    b_ref_hi = (c2 * T_hi / m + b_hi * b_hi) ** 0.5
    if b_ref_lo <= 0.0:
        raise ValueError(
            "T bounds and b_NT bounds cannot both start at 0 (b_ref_lo would be 0, "
            "and f_turb = b_NT²/b_ref² is then undefined); set T_lo > 0")
    f_lo = min(max(b_lo * b_lo / (b_ref_hi * b_ref_hi), 0.0), 1.0)
    f_hi = min(max(b_hi * b_hi / (b_ref_lo * b_ref_lo), 0.0), 1.0)
    if f_hi - f_lo < 1e-9:
        f_hi = min(1.0, f_lo + 1e-9)
    return (b_ref_lo, b_ref_hi), (f_lo, f_hi)


def pipeline_to_turbfrac(pipeline, *, T_bounds, b_NT_bounds):
    """Rebuild a fitted ``ThermalBroadening`` pipeline in ``(b_ref, f_turb)``.

    The optimizer and the sampler want different coordinates for the SAME model.
    In ``(T, b_other)`` a physical ``(T, b_NT)`` rectangle is exactly the parameter
    box — independent bijectors, no enclosure slop — which is what a least-squares
    fit needs, since it has no priors and would otherwise be free to stop anywhere
    inside a merely-enclosing box. In ``(b_ref, f_turb)`` that same rectangle is a
    curved wedge, but an ensemble sampler mixes far better there (on one multi-ion
    fit: R-hat 1.04 and ESS ~2900, against 1.30 and ~500 when sampling
    ``(T, b_other)``). So: descend in Cartesian, sample in polar.

    The value map is exact (it is the inverse of :func:`turbfrac_to_T` /
    :func:`turbfrac_to_b_turb`) and the flat parameter ORDER is unchanged — both
    broadening classes contribute exactly two array leaves in the same slot and
    bounds are statics, not leaves. Only the parameter names and their ``uses_log``
    flags differ.

    Returns a bare pipeline rather than a ``FitResult`` on purpose: ``cov_raw`` is
    ``pinv(JᵀJ)`` in the OLD raw coordinates and would need a push-forward to stay
    meaningful. Report the least-squares result BEFORE converting, then convert
    only to seed the sampler.

    The returned ``(b_ref, f_turb)`` box is the enclosure of the rectangle, which is
    strictly larger; pair it with ``PriorSpec(broadening=BroadeningPrior(...))`` on
    the same ranges so the sampler still sees the exact edge.
    """
    import equinox as eqx

    absorbers = []
    for i, a in enumerate(pipeline.absorbers):
        br = a.broadening
        if isinstance(br, TurbFractionBroadening):
            absorbers.append(a)
            continue
        if not isinstance(br, ThermalBroadening):
            raise TypeError(
                f"pipeline_to_turbfrac: absorber {i} uses {type(br).__name__}; only "
                f"ThermalBroadening (and pass-through TurbFractionBroadening) are "
                f"supported.")
        if "b" in a.frozen_params or "T" in a.frozen_params:
            # freeze keys mean different things in the two parametrizations
            # ('T' is a no-op under turb_frac, 'b' kills BOTH of its parameters),
            # so converting a frozen broadening would silently change what is held.
            raise ValueError(
                f"pipeline_to_turbfrac: absorber {i} freezes {sorted(a.frozen_params)}; "
                f"broadening freeze keys are not equivalent across parametrizations. "
                f"Convert an unfrozen fit, or build the pipeline as turb_frac directly.")

        m = min(a.line_mass_amu)          # same default the turb_frac factory uses
        T = float(log_bounded(br.T_raw, br.T_lo, br.T_hi))
        b_NT = float(bounded(br.b_other_raw, br.b_other_lo, br.b_other_hi))
        b_ref = (THERMAL_B_COEF * THERMAL_B_COEF * T / m + b_NT * b_NT) ** 0.5
        f_turb = (b_NT * b_NT) / (b_ref * b_ref)

        (b_lo, b_hi), (f_lo, f_hi) = physical_to_turbfrac_box(T_bounds, b_NT_bounds, m)
        b_ref = min(max(b_ref, b_lo), b_hi)
        f_turb = min(max(f_turb, f_lo), f_hi)
        new_br = TurbFractionBroadening(
            b_ref_raw=bounded_inv(b_ref, b_lo, b_hi),
            b_ref_lo=b_lo, b_ref_hi=b_hi,
            f_turb_raw=bounded_inv(f_turb, f_lo, f_hi),
            ref_mass_amu=float(m), f_turb_lo=f_lo, f_turb_hi=f_hi)
        absorbers.append(eqx.tree_at(lambda q: q.broadening, a, replace=new_br))
    return eqx.tree_at(lambda q: q.absorbers, pipeline, replace=tuple(absorbers))


class Broadening(eqx.Module):
    """Base class for all broadening modules.

    Subclasses must implement :meth:`b_per_line`, which returns the total Doppler ``b``
    in km/s for each line, given each line's atomic mass (amu) and ion-index in the
    parent absorber's ion table.
    """

    def b_per_line(
        self, line_mass_amu: jax.Array, line_ion_idx: jax.Array
    ) -> jax.Array:  # pragma: no cover (abstract)
        """Total Doppler ``b`` (km/s) of every line.

        Parameters
        ----------
        line_mass_amu : array, shape ``(n_lines,)``
            Atomic mass of each line's ion, in amu (sets the thermal width).
        line_ion_idx : int array, shape ``(n_lines,)``
            Index of each line's ion in the parent absorber's table of distinct ions.

        Returns
        -------
        array, shape ``(n_lines,)``
            Doppler parameter per line, km/s.
        """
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
        """Thermal width at ``T`` for each line's mass, in quadrature with ``b_other`` (km/s)."""
        T = log_bounded(self.T_raw, self.T_lo, self.T_hi)
        b_other = bounded(self.b_other_raw, self.b_other_lo, self.b_other_hi)
        b_th = THERMAL_B_COEF * jnp.sqrt(T / line_mass_amu)
        return jnp.sqrt(b_th * b_th + b_other * b_other)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        """``<prefix>_T`` (log axis, freeze key ``"T"``) then ``<prefix>_b_other`` (linear
        axis, freeze key ``"b"``). See :meth:`Broadening.param_specs`."""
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
    prior-box corner where the sigmoid metric is singular, which is what stops
    an ensemble sampler from mixing. ``(b_ref, f_turb)``
    makes that direction axis-aligned: ``b_ref`` is what the data constrain,
    ``f_turb`` is a bounded rectangular direction that can be flat without
    railing anything.

    Notes: the implied prior differs from ``ThermalBroadening`` (flat in
    ``b_ref × f_turb`` is NOT log-uniform ``T`` × uniform ``b_NT``). Both a hard
    ``T`` box and a matching prior density are available WITHOUT giving up this
    geometry: pass ``bounds={"T": ..., "b_NT": ...}`` to
    :func:`tahr.build_voigt_absorber` (see :func:`physical_to_turbfrac_box`) and
    ``PriorSpec(broadening=BroadeningPrior(...))`` for the density, applied with
    the exact change-of-variables Jacobian, so ``ThermalBroadening`` is not
    needed merely to bound ``T``. ``freeze=("b",)`` freezes the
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
    # The default (0, 1) is the full range. Statics are not pytree leaves, so
    # these two bounds do not enter the flat parameter order that
    # tahr/_params.py depends on. Narrowed only when the caller states T and
    # b_NT bounds (see physical_to_turbfrac_box).
    f_turb_lo: float = eqx.field(static=True, default=0.0)
    f_turb_hi: float = eqx.field(static=True, default=1.0)

    def b_per_line(self, line_mass_amu: jax.Array, line_ion_idx: jax.Array) -> jax.Array:
        """``b_ref * sqrt(f_turb + (1 - f_turb) * ref_mass_amu / m)`` per line (km/s)."""
        b_ref = bounded(self.b_ref_raw, self.b_ref_lo, self.b_ref_hi)
        f = bounded(self.f_turb_raw, self.f_turb_lo, self.f_turb_hi)
        return b_ref * jnp.sqrt(f + (1.0 - f) * self.ref_mass_amu / line_mass_amu)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        """``<prefix>_b_ref`` then ``<prefix>_f_turb``, both on linear axes and both under
        the freeze key ``"b"``. See :meth:`Broadening.param_specs`."""
        specs = []
        if include_frozen or "b" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_b_ref", float(self.b_ref_raw),
                float(self.b_ref_lo), float(self.b_ref_hi),
                uses_log=False, kind="absorber", logical_kind="b", freeze_key="b",
                select=lambda p: select_broadening(p).b_ref_raw))
            specs.append(ParamSpec(
                f"{prefix}_f_turb", float(self.f_turb_raw),
                float(self.f_turb_lo), float(self.f_turb_hi),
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
        """Thermal width at the temperature of each line's ion group, in quadrature with
        the shared ``b_other`` (km/s)."""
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
        """``<prefix>_T_group{k}`` per group (log axis, freeze key ``"T"``; all share one
        array leaf) then ``<prefix>_b_other``. See :meth:`Broadening.param_specs`."""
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
        """Each line takes its ion's own total ``b`` (km/s); the masses are not used."""
        b = bounded(
            self.b_raw_per_ion, jnp.asarray(self.b_lo_per_ion), jnp.asarray(self.b_hi_per_ion)
        )
        return b[line_ion_idx]

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        """``<prefix>_b_<ion>`` per distinct ion (linear axis, freeze key ``"b"``; all
        share one array leaf). See :meth:`Broadening.param_specs`."""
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
        """``b_kms`` for every line."""
        return jnp.full(line_mass_amu.shape, self.b_kms)

    def param_specs(self, *, prefix, frozen, distinct_ions, select_broadening,
                    include_frozen=False):
        """Empty list: this module has no free parameters."""
        return []  # no free parameters
