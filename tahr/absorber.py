"""Voigt-profile absorber model.

The single user-facing entry point is :func:`build_voigt_absorber`, which constructs a
:class:`VoigtAbsorber` from a list of tempnames, a redshift, a broadening spec, and
optional bounds. The absorber's :meth:`VoigtAbsorber.tau` evaluates the total optical
depth at a vector of observed-frame wavelengths.

This is the only module that imports :func:`exojax.special.faddeeva.rewofz`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from astropy import units as u
from exojax.special.faddeeva import rewofz, rewofzs2

from ._constants import C_AS, C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI, THERMAL_B_COEF
from ._params import ParamSpec
from ._units import _strip_units
from .atomic import CATALOG, LineCatalog
from .bijectors import bounded, bounded_inv, log_bounded, log_bounded_inv
from .broadening import (
    Broadening,
    FrozenBroadening,
    GroupedThermalBroadening,
    PerIonTotalBroadening,
    ThermalBroadening,
    TurbFractionBroadening,
    physical_to_turbfrac_box,
)

__all__ = ["VoigtAbsorber", "build_voigt_absorber", "build_absorber_components"]


# Voigt profile via the Faddeeva function, piecewise (Algorithm 916 + asymptotic):
#   * inner region (|z|^2 < 112): ``rewofz``, the Algorithm-916 Doppler-core
#     routine. Exact in the core, but drops the Lorentzian tail entirely outside
#     this region — by u ~ 20 the value is ~10^-19 below truth, by u ~ 50 it's
#     exactly 0. Damped lines (high-N HI, DLAs, strong metal doublets) lose
#     their wings completely if this routine is used alone.
#   * outer region (|z|^2 >= 112): ``rewofzs2``, the asymptotic representation,
#     accurate to ~1e-6 per its docstring.
# Both branches are traced under jnp.where (JAX semantics) but neither produces
# NaN, so the gradient stays clean.
def _voigt_full(u, a):
    z2 = u * u + a * a
    return jnp.where(z2 < 112.0, rewofz(u, a), rewofzs2(u, a))


# Vectorized for 2-D (n_wave, n_lines) grids.
_rewofz_vec = jnp.vectorize(_voigt_full)


# Wide default bounds for each parameter type. Used whenever the user did not supply
# a bound in the `bounds=` dict.
_DEFAULT_N_BOUNDS = (1e8, 1e22)
_DEFAULT_V_BOUNDS = (-500.0, 500.0)
_DEFAULT_B_BOUNDS = (0.1, 500.0)
_DEFAULT_T_BOUNDS = (10.0, 1e8)


_FREEZABLE_PARAM_NAMES = ("v", "N", "T", "b")


class VoigtAbsorber(eqx.Module):
    """A Voigt-profile absorber at a fixed redshift, with multiple transitions of
    one or more ions sharing column densities, broadening, and velocity offset.

    All static fields are tuples of plain Python numbers (hashable) so equinox is
    happy and jit will trace the absorber cleanly.

    ``frozen_params`` is a static frozenset of parameter names that should not be
    moved by :func:`tahr.least_squares_fit`'s default filter. Recognized names:
    ``"v"`` (velocity offset), ``"N"`` (all column densities), ``"T"`` (every
    temperature in the broadening module), ``"b"`` (every Doppler in the
    broadening module). The fit-time filter walks this set and masks the
    corresponding ``*_raw`` leaves as non-trainable.
    """

    # --- static structure (line table) ---
    z: float = eqx.field(static=True)
    line_lam0_aa: tuple = eqx.field(static=True)
    line_gamma_hz: tuple = eqx.field(static=True)
    line_f: tuple = eqx.field(static=True)
    line_mass_amu: tuple = eqx.field(static=True)
    line_ion_idx: tuple = eqx.field(static=True)
    distinct_ions: tuple = eqx.field(static=True)
    n_ions: int = eqx.field(static=True)
    line_tempnames: tuple = eqx.field(static=True)

    # --- per-parameter bounds ---
    N_lo_per_ion: tuple = eqx.field(static=True)
    N_hi_per_ion: tuple = eqx.field(static=True)
    v_lo: float = eqx.field(static=True)
    v_hi: float = eqx.field(static=True)

    # --- trainable raw parameters ---
    N_raw_per_ion: jax.Array
    v_raw: jax.Array
    broadening: Broadening

    # --- freeze flags (last, with default — must come after all required fields) ---
    frozen_params: frozenset = eqx.field(static=True, default_factory=frozenset)

    def _line_arrays(self):
        lam0 = jnp.asarray(self.line_lam0_aa)
        gamma = jnp.asarray(self.line_gamma_hz)
        f = jnp.asarray(self.line_f)
        mass = jnp.asarray(self.line_mass_amu)
        ion_idx = jnp.asarray(self.line_ion_idx)
        return lam0, gamma, f, mass, ion_idx

    def tau(self, wavelengths_aa: jax.Array) -> jax.Array:
        """Return total optical depth ``τ`` at each observed wavelength.

        Parameters
        ----------
        wavelengths_aa : array of shape ``(n_wave,)``
            Observed-frame wavelengths in Å.

        Returns
        -------
        array of shape ``(n_wave,)``
            Total optical depth summed over all transitions of this absorber.
        """
        lam0, gamma_hz, f, mass, ion_idx = self._line_arrays()
        v = bounded(self.v_raw, self.v_lo, self.v_hi)
        one_plus_z_eff = (1.0 + self.z) * (1.0 + v / C_KMS)
        nu_rest = C_AS / (wavelengths_aa / one_plus_z_eff)  # (n_wave,)
        nu0 = C_AS / lam0  # (n_lines,)

        N_lin = log_bounded(
            self.N_raw_per_ion,
            jnp.asarray(self.N_lo_per_ion),
            jnp.asarray(self.N_hi_per_ion),
        )  # (n_ions,)
        N_line = N_lin[ion_idx]  # (n_lines,)
        b_line = self.broadening.b_per_line(mass, ion_idx)  # (n_lines,)

        sigma_D = b_line * nu0 / C_KMS  # Hz, (n_lines,)
        a = gamma_hz / (4.0 * jnp.pi * sigma_D)  # dimensionless, (n_lines,)
        u_grid = (nu_rest[:, None] - nu0[None, :]) / sigma_D[None, :]  # (n_wave, n_lines)
        H = _rewofz_vec(u_grid, a[None, :])  # (n_wave, n_lines)

        tau_lines = (
            N_line[None, :]
            * PREFACTOR_TAU_CM2_HZ
            * f[None, :]
            / (SQRT_PI * sigma_D[None, :])
            * H
        )
        return jnp.sum(tau_lines, axis=1)

    def param_specs(self, *, index: int, include_frozen: bool = False):
        """Free-parameter descriptors for this absorber in flat order: N (per ion),
        ``v``, then broadening params. See :mod:`tahr._params`.

        With ``include_frozen=True`` frozen params are also emitted (tagged with
        ``freeze_key``) so the fit can build its freeze mask from the same source.
        """
        prefix = f"absorber_{index}"
        frozen = self.frozen_params
        specs = []
        if include_frozen or "N" not in frozen:
            for j, ion in enumerate(self.distinct_ions):
                specs.append(ParamSpec(
                    f"{prefix}_N_{ion}", float(self.N_raw_per_ion[j]),
                    float(self.N_lo_per_ion[j]), float(self.N_hi_per_ion[j]),
                    uses_log=True, kind="absorber", logical_kind="N", freeze_key="N",
                    select=lambda p, i=index: p.absorbers[i].N_raw_per_ion))
        if include_frozen or "v" not in frozen:
            specs.append(ParamSpec(
                f"{prefix}_v", float(self.v_raw), float(self.v_lo), float(self.v_hi),
                uses_log=False, kind="absorber", logical_kind="v", freeze_key="v",
                select=lambda p, i=index: p.absorbers[i].v_raw))
        specs += self.broadening.param_specs(
            prefix=prefix, frozen=frozen, distinct_ions=self.distinct_ions,
            select_broadening=lambda p, i=index: p.absorbers[i].broadening,
            include_frozen=include_frozen)
        return specs


# --- factory ---


def _strip_bound(value, expected_unit):
    if isinstance(value, tuple) and len(value) == 2:
        lo = _strip_units(value[0], expected_unit)
        hi = _strip_units(value[1], expected_unit)
        if not lo < hi:
            raise ValueError(f"bound {value!r} is not (lo < hi)")
        return float(lo), float(hi)
    raise ValueError(f"bounds entry must be a (lo, hi) tuple, got {value!r}")


def _resolve_bound(
    bounds: Mapping[str, tuple] | None,
    name: str,
    default: tuple[float, float],
    unit: u.UnitBase,
) -> tuple[float, float]:
    if bounds is None or name not in bounds:
        return default
    return _strip_bound(bounds[name], unit)


def _coerce_broadening(
    spec: Mapping | Broadening,
    distinct_ions: Sequence[str],
    bounds: Mapping[str, tuple] | None,
    line_mass_amu: Sequence[float] | None = None,
) -> Broadening:
    """Build a Broadening module from a dict spec (or pass through a pre-built one)."""
    if isinstance(spec, Broadening):
        return spec
    if not isinstance(spec, Mapping):
        raise TypeError(f"broadening_spec must be a dict or Broadening, got {type(spec)}")
    kind = spec.get("kind")
    if kind is None:
        raise ValueError("broadening_spec dict must include 'kind'")

    if kind == "thermal":
        T_init = float(spec.get("T_initial", 1e4))
        b_init = float(spec.get("b_other_initial", 10.0))
        T_lo, T_hi = _resolve_bound(bounds, "T", _DEFAULT_T_BOUNDS, u.K)
        b_lo, b_hi = _resolve_bound(bounds, "b_other", _DEFAULT_B_BOUNDS, u.km / u.s)
        return ThermalBroadening(
            T_raw=log_bounded_inv(T_init, T_lo, T_hi),
            T_lo=T_lo,
            T_hi=T_hi,
            b_other_raw=bounded_inv(b_init, b_lo, b_hi),
            b_other_lo=b_lo,
            b_other_hi=b_hi,
        )

    if kind == "grouped_thermal":
        groups = spec.get("groups")
        T_initial = spec.get("T_initial")
        if groups is None or T_initial is None:
            raise ValueError("'grouped_thermal' requires 'groups' and 'T_initial' dicts")
        # groups is dict[group_name → list_of_ions]; build ion → group mapping
        group_names = list(groups.keys())
        ion_to_group = np.zeros(len(distinct_ions), dtype=np.int32)
        for gi, gname in enumerate(group_names):
            for ion in groups[gname]:
                if ion not in distinct_ions:
                    raise ValueError(
                        f"group {gname!r} contains ion {ion!r} not in absorber ions {distinct_ions}"
                    )
                ion_to_group[distinct_ions.index(ion)] = gi
        T_per_group = np.asarray(
            [float(T_initial[g]) for g in group_names], dtype=np.float64
        )
        T_lo_per_group = []
        T_hi_per_group = []
        for g in group_names:
            key = f"T_{g}"
            lo, hi = _resolve_bound(bounds, key, _DEFAULT_T_BOUNDS, u.K)
            T_lo_per_group.append(lo)
            T_hi_per_group.append(hi)
        b_init = float(spec.get("b_other_initial", 10.0))
        b_lo, b_hi = _resolve_bound(bounds, "b_other", _DEFAULT_B_BOUNDS, u.km / u.s)
        return GroupedThermalBroadening(
            T_raw_per_group=log_bounded_inv(
                T_per_group, np.asarray(T_lo_per_group), np.asarray(T_hi_per_group)
            ),
            T_lo_per_group=tuple(T_lo_per_group),
            T_hi_per_group=tuple(T_hi_per_group),
            b_other_raw=bounded_inv(b_init, b_lo, b_hi),
            b_other_lo=b_lo,
            b_other_hi=b_hi,
            ion_to_group_idx=tuple(int(x) for x in ion_to_group),
        )

    if kind == "turb_frac":
        # (b_ref, f_turb): total b of the reference (default: lightest) ion mass +
        # turbulent variance fraction. Geometry-friendly twin of "thermal" — see
        # TurbFractionBroadening. Init accepts either {b_ref_initial, f_turb_initial}
        # or the legacy {T_initial, b_other_initial} (converted exactly).
        ref_mass = spec.get("ref_mass_amu")
        if ref_mass is None:
            if not line_mass_amu:
                raise ValueError(
                    "'turb_frac' needs 'ref_mass_amu' when line masses are unavailable")
            ref_mass = min(line_mass_amu)
        ref_mass = float(ref_mass)
        # The box may be stated either in sampling coordinates ("b_ref") or in
        # physical ones ("T" + "b_NT"). The physical spelling is preferred: it is
        # meaningful, and it TRACKS ref_mass_amu, which defaults to the lightest
        # ion and so changes silently when the ion list does — the trap that
        # turned a b_ref ceiling of 30 km/s from a 7.6e5 K prior into a 5.5e4 K
        # one when H I was added to a metal-line fit.
        # "b_NT" is the trigger, not "T": callers routinely pass ONE bounds dict
        # covering several broadening kinds, in which "T" is meant for
        # ThermalBroadening and has always been ignored here. "b_NT" is a new key
        # with no other meaning, so keying off it is unambiguous and keeps every
        # existing config working untouched.
        has_bNT = bounds is not None and "b_NT" in bounds
        if has_bNT and "T" not in bounds:
            raise ValueError(
                "'turb_frac' bounds: 'b_NT' was given without 'T'. The (b_ref, "
                "f_turb) box is derived from all four numbers, so both are required "
                "(or neither, to bound 'b_ref' directly).")
        if has_bNT and "b_ref" in bounds:
            raise ValueError(
                "'turb_frac' bounds: give either ('T', 'b_NT') or 'b_ref', not both — "
                "they are two spellings of the same box and there is no sane precedence. "
                "Drop 'b_ref'; it is derived from the physical bounds.")
        if has_bNT:
            T_bounds = _strip_bound(bounds["T"], u.K)
            bNT_bounds = _strip_bound(bounds["b_NT"], u.km / u.s)
            (b_lo, b_hi), (f_lo, f_hi) = physical_to_turbfrac_box(
                T_bounds, bNT_bounds, ref_mass)
        else:
            b_lo, b_hi = _resolve_bound(bounds, "b_ref", _DEFAULT_B_BOUNDS, u.km / u.s)
            f_lo, f_hi = 0.0, 1.0
        if "b_ref_initial" in spec or "f_turb_initial" in spec:
            b_ref_init = float(spec.get("b_ref_initial", 15.0))
            f_init = float(spec.get("f_turb_initial", 0.8))
        elif "T_initial" in spec or "b_other_initial" in spec:
            T_init = float(spec.get("T_initial", 1e4))
            b_other = float(spec.get("b_other_initial", 10.0))
            b_th2 = THERMAL_B_COEF * THERMAL_B_COEF * T_init / ref_mass
            b_ref_init = (b_other * b_other + b_th2) ** 0.5
            f_init = b_other * b_other / (b_other * b_other + b_th2)
        else:
            b_ref_init, f_init = 15.0, 0.8
        # A derived box can be much narrower than the defaults, and the legacy
        # {T_initial, b_other_initial} path above computes an init with no
        # knowledge of it; clip so bounded_inv never sees an out-of-range value.
        b_ref_init = min(max(b_ref_init, b_lo), b_hi)
        f_init = min(max(f_init, f_lo), f_hi)
        return TurbFractionBroadening(
            b_ref_raw=bounded_inv(b_ref_init, b_lo, b_hi),
            b_ref_lo=b_lo,
            b_ref_hi=b_hi,
            f_turb_raw=bounded_inv(f_init, f_lo, f_hi),
            ref_mass_amu=ref_mass,
            f_turb_lo=f_lo,
            f_turb_hi=f_hi,
        )

    if kind == "per_ion_total":
        b_init_dict = spec.get("b_initial")
        if b_init_dict is None:
            raise ValueError("'per_ion_total' requires 'b_initial' dict keyed by ion")
        b_init = np.asarray(
            [float(b_init_dict[ion]) for ion in distinct_ions], dtype=np.float64
        )
        lo_list, hi_list = [], []
        for ion in distinct_ions:
            key = f"b_{ion}"
            lo, hi = _resolve_bound(bounds, key, _DEFAULT_B_BOUNDS, u.km / u.s)
            lo_list.append(lo)
            hi_list.append(hi)
        return PerIonTotalBroadening(
            b_raw_per_ion=bounded_inv(b_init, np.asarray(lo_list), np.asarray(hi_list)),
            b_lo_per_ion=tuple(lo_list),
            b_hi_per_ion=tuple(hi_list),
        )

    if kind == "frozen":
        b_kms = spec.get("b_kms")
        if b_kms is None:
            raise ValueError("'frozen' requires 'b_kms' float")
        return FrozenBroadening(b_kms=float(b_kms))

    raise ValueError(f"unknown broadening kind {kind!r}")


def build_voigt_absorber(
    line_tempnames: Sequence[str],
    z: float,
    broadening_spec: Mapping | Broadening,
    *,
    N_initial: Mapping[str, float] | float = 1e13,
    v_initial: float = 0.0,
    bounds: Mapping[str, tuple] | None = None,
    catalog: LineCatalog = CATALOG,
    freeze: Sequence[str] = (),
) -> VoigtAbsorber:
    """Construct a :class:`VoigtAbsorber` from tempnames, redshift, and broadening spec.

    Parameters
    ----------
    line_tempnames : sequence of str
        Tempnames (e.g. ``["HI_1215", "HI_1025", "OVI_1031"]``) to include in this absorber. All
        must be present in ``catalog``.
    z : float
        Absorber redshift. Static — not a fitted parameter (use ``v`` for offsets).
    broadening_spec : dict or Broadening
        Either a pre-built :class:`Broadening` module or a dict ``{"kind": "thermal",
        ...}`` etc. See module docstring for accepted dict shapes.
    N_initial : float or dict[str → float], default 1e13
        Column density init in cm⁻². If a dict, keys are ion names (e.g. ``"HI"``,
        ``"CIII"``). If a scalar, applied to every distinct ion.
    v_initial : float, default 0.0
        Velocity offset init in km/s.
    bounds : dict, optional
        Per-parameter bounds. Keys: ``"N_<ion>"``, ``"v"``, ``"b_other"``, ``"T"``,
        ``"T_<group>"``, ``"b_<ion>"``, ``"b_ref"`` (turb_frac). Values are
        ``(lo, hi)`` tuples in the unit from the spec table (cm⁻², km/s, K).
        Astropy Quantities are accepted and stripped.

        For ``turb_frac`` you may instead give the box physically as ``"T"`` (K)
        **and** ``"b_NT"`` (km/s) — both or neither, and not alongside
        ``"b_ref"``. The enclosing ``(b_ref, f_turb)`` box is then derived at the
        absorber's reference mass, so it tracks ``ref_mass_amu`` instead of
        silently changing meaning when the ion list does. Note the derived box
        is a strict enclosure (a rectangle in ``(T, b_NT)`` is not a box in the
        sampling coordinates); pair it with
        ``PriorSpec(broadening=BroadeningPrior(...))`` for the exact edge.
        Otherwise ``f_turb`` stays hard-bounded to (0, 1).
    catalog : LineCatalog, default CATALOG
        Atomic line catalog.
    freeze : sequence of str, optional
        Names of parameter groups to hold fixed during a fit. The default
        :func:`tahr.least_squares_fit` filter respects this. Recognized names:

        * ``"v"`` — velocity offset
        * ``"N"`` — all column densities (every ion)
        * ``"T"`` — all temperatures in the broadening module
        * ``"b"`` — all Doppler parameters in the broadening module

        Example::

            build_voigt_absorber(..., freeze=("v", "b"))

        is the tahr-equivalent of the legacy ``fix_v=True, fix_b=True``.
    """
    if not line_tempnames:
        raise ValueError("line_tempnames is empty")

    # Build per-line table from the catalog.
    refs = catalog.lookup_many(line_tempnames)
    distinct_ions: list[str] = []
    for r in refs:
        if r.ion not in distinct_ions:
            distinct_ions.append(r.ion)
    n_ions = len(distinct_ions)
    ion_to_idx = {ion: i for i, ion in enumerate(distinct_ions)}

    lam0 = tuple(r.lam0_aa for r in refs)
    gamma = tuple(r.gamma_hz for r in refs)
    f_vals = tuple(r.f for r in refs)
    mass = tuple(r.mass_amu for r in refs)
    ion_idx = tuple(ion_to_idx[r.ion] for r in refs)

    # Column density init: build per-ion array.
    if isinstance(N_initial, Mapping):
        N_init_arr = np.asarray(
            [float(N_initial[ion]) for ion in distinct_ions], dtype=np.float64
        )
    else:
        N_init_arr = np.full(n_ions, float(N_initial), dtype=np.float64)

    # N bounds per ion.
    N_lo_list: list[float] = []
    N_hi_list: list[float] = []
    for ion in distinct_ions:
        key = f"N_{ion}"
        lo, hi = _resolve_bound(bounds, key, _DEFAULT_N_BOUNDS, u.cm**-2)
        N_lo_list.append(lo)
        N_hi_list.append(hi)

    # v bound.
    v_lo, v_hi = _resolve_bound(bounds, "v", _DEFAULT_V_BOUNDS, u.km / u.s)
    v_init = _strip_units(v_initial, u.km / u.s)

    # Broadening.
    broadening = _coerce_broadening(broadening_spec, distinct_ions, bounds,
                                    line_mass_amu=mass)

    # Validate freeze names early so typos surface here, not inside the fit.
    freeze_set = frozenset(freeze)
    unknown = freeze_set - set(_FREEZABLE_PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown freeze names {sorted(unknown)}; allowed: {list(_FREEZABLE_PARAM_NAMES)}"
        )

    return VoigtAbsorber(
        z=float(z),
        line_lam0_aa=lam0,
        line_gamma_hz=gamma,
        line_f=f_vals,
        line_mass_amu=mass,
        line_ion_idx=ion_idx,
        distinct_ions=tuple(distinct_ions),
        n_ions=n_ions,
        line_tempnames=tuple(r.tempname for r in refs),  # canonical names
        N_lo_per_ion=tuple(N_lo_list),
        N_hi_per_ion=tuple(N_hi_list),
        v_lo=v_lo,
        v_hi=v_hi,
        N_raw_per_ion=log_bounded_inv(N_init_arr, np.asarray(N_lo_list), np.asarray(N_hi_list)),
        v_raw=bounded_inv(v_init, v_lo, v_hi),
        broadening=broadening,
        frozen_params=freeze_set,
    )


def build_absorber_components(
    line_tempnames: Sequence[str],
    z: float,
    v_initials: Sequence[float],
    broadening_spec: Mapping | Broadening,
    *,
    N_initial: Mapping[str, float] | float = 1e13,
    bounds: Mapping[str, tuple] | None = None,
    N_bounds_default: tuple[float, float] | None = None,
    N_bounds_overrides: Mapping[str, tuple] | None = None,
    catalog: LineCatalog = CATALOG,
    freeze: Sequence[str] = (),
) -> tuple[VoigtAbsorber, ...]:
    """Build several velocity components that **share** one line set and bounds.

    Returns one :class:`VoigtAbsorber` per entry in ``v_initials``; all share the same
    ``line_tempnames``, ``z``, broadening spec, and bounds, differing only in starting
    velocity. This is the multi-component idiom of a single absorber system (the legacy
    "N velocity components of one cloud"). The components are independent absorbers, so
    the returned tuple drops straight into ``AbsorptionPipeline(absorbers=...)``.

    To model **different line sets** (e.g. a low-ion phase and a high-ion phase), call
    this (or :func:`build_voigt_absorber`) once per line set and concatenate the tuples::

        low  = build_absorber_components(["HI", "CII", "CIII"], z, v_initials=(...))
        high = build_absorber_components(["CIV", "OVI"], z, v_initials=(...))
        pipeline = AbsorptionPipeline(absorbers=low + high, continuum=..., lsf=...)

    Parameters
    ----------
    line_tempnames, z, broadening_spec, N_initial, catalog, freeze
        As in :func:`build_voigt_absorber`; applied identically to every component.
    v_initials : sequence of float
        Starting velocity (km/s) for each component — its length sets the component
        count.
    bounds : dict, optional
        Per-parameter bounds passed through to every component (keys ``"v"``,
        ``"b_other"``, ``"T"``, ``"N_<ion>"``, ...). Takes precedence over
        ``N_bounds_default`` / ``N_bounds_overrides`` for any key it sets.
    N_bounds_default : (lo, hi), optional
        Convenience: applied as the ``N_<ion>`` bound for **every** ion in the line set
        (ions are derived from the catalog), so the caller need not spell out one entry
        per ion.
    N_bounds_overrides : dict[ion -> (lo, hi)], optional
        Per-ion overrides on top of ``N_bounds_default`` (keys are ion names, e.g.
        ``{"HI": (1e9, 1e21)}`` to let HI reach DLA columns).
    """
    if len(v_initials) == 0:
        raise ValueError("v_initials is empty; need at least one starting velocity")

    # Distinct ions in catalog order (same derivation build_voigt_absorber uses).
    ions = list(dict.fromkeys(catalog.lookup(t).ion for t in line_tempnames))

    # Assemble the shared bounds dict: per-ion N default, then per-ion overrides, then
    # any explicit `bounds` the caller passed (most specific — wins).
    assembled: dict[str, tuple] = {}
    if N_bounds_default is not None:
        for ion in ions:
            assembled[f"N_{ion}"] = N_bounds_default
    if N_bounds_overrides is not None:
        for ion, b in N_bounds_overrides.items():
            assembled[f"N_{ion}"] = b
    if bounds is not None:
        assembled.update(bounds)

    return tuple(
        build_voigt_absorber(
            line_tempnames=line_tempnames,
            z=z,
            broadening_spec=broadening_spec,
            N_initial=N_initial,
            v_initial=v,
            bounds=assembled,
            catalog=catalog,
            freeze=freeze,
        )
        for v in v_initials
    )
