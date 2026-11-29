"""Free-parameter registry for the MCMC layer.

The canonical enumeration of a pipeline's free parameters (in flat-vector order)
lives in :func:`tahr._params.walk_param_specs`; each model component describes its
own parameters there. This module wraps that with the name/index lookups used by
the prior and ordering machinery.

Parameter name conventions (flat order):
  absorber_{i}_N_{ion}, absorber_{i}_v, absorber_{i}_T, absorber_{i}_T_group{k},
  absorber_{i}_b_other, absorber_{i}_b_{ion},
  continuum_{pi}_loc{k}, continuum_{pi}_coef{k}
kinds: "absorber" | "continuum_loc" | "continuum_coef".
``uses_log=True`` for column densities (N) and temperatures (T).

Continuum knot LOCATIONS are sampled by default on the PHYSICAL wavelength
axis: each piece's locations form an ordered group over the piece domain
(exact stick-breaking transform + Jacobian, same machinery as VelocityOrder),
and the joint softplus-cumsum map to the pipeline's ``knot_loc_raw`` is
inverted in closed form per evaluation. ``sample_continuum_loc=False`` holds
them at their fitted values instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._params import walk_param_specs
from ..pipeline import AbsorptionPipeline

__all__ = ["ParamEntry", "ParamRegistry", "build_registry", "_walk_param_entries"]


def _walk_param_entries(pipeline: AbsorptionPipeline):
    """Return ``(name, (lo, hi), uses_log, kind)`` per free parameter, flat order.

    Back-compat shim over :func:`tahr._params.walk_param_specs` (the canonical
    enumeration). Frozen params are skipped; bounds are the pipeline's LM hard bounds.
    """
    return [
        (s.name, (s.lo, s.hi), s.uses_log, s.kind) for s in walk_param_specs(pipeline)
    ]


@dataclass(frozen=True)
class LocGroup:
    """One continuum piece's knot-location entries (full-flat indices) + domain."""

    entry_indices: tuple[int, ...]
    lo: float
    hi: float


@dataclass(frozen=True)
class ParamEntry:
    """One pipeline parameter in the registry (see :class:`tahr._params.ParamSpec`)."""

    name: str
    lo: float           # physical lower bound (overridable via PriorSpec)
    hi: float           # physical upper bound
    uses_log: bool      # True -> sampling axis is log10(value) (N, T)
    kind: str           # "absorber" | "continuum_loc" | "continuum_coef" | "wave_offset"
    logical_kind: str   # coarse kind for PriorSpec.by_kind: N/v/T/b/fturb/coef/loc/dv


def _absorber_index(name: str) -> int | None:
    if not name.startswith("absorber_"):
        return None
    try:
        return int(name.split("_")[1])
    except (IndexError, ValueError):
        return None


@dataclass(frozen=True)
class ParamRegistry:
    """Flat-order parameter metadata + name/index lookups.

    ``entries`` is the FULL flat order (incl. continuum knot locations).
    ``sampled`` are the indices actually sampled (continuum_loc excluded unless
    ``sample_continuum_loc=True``). All public arrays/names are over the SAMPLED
    subset, in sampled order.
    """

    entries: tuple[ParamEntry, ...]
    sampled: tuple[int, ...]
    loc_groups: tuple = ()          # LocGroup per continuum piece (full-flat idx)

    @property
    def names(self) -> tuple[str, ...]:
        """Sampled parameter names, in sampled order."""
        return tuple(self.entries[i].name for i in self.sampled)

    @property
    def n_sampled(self) -> int:
        """Number of sampled parameters."""
        return len(self.sampled)

    @property
    def lo_phys(self) -> np.ndarray:
        """Pipeline hard lower bounds of the sampled parameters (physical units)."""
        return np.array([self.entries[i].lo for i in self.sampled], float)

    @property
    def hi_phys(self) -> np.ndarray:
        """Pipeline hard upper bounds of the sampled parameters (physical units)."""
        return np.array([self.entries[i].hi for i in self.sampled], float)

    @property
    def uses_log(self) -> np.ndarray:
        """True where a sampled parameter's axis is log10 (N, T)."""
        return np.array([self.entries[i].uses_log for i in self.sampled], bool)

    @property
    def kinds(self) -> tuple[str, ...]:
        """Logical kind of each sampled parameter (the keys of ``PriorSpec.by_kind``)."""
        return tuple(self.entries[i].logical_kind for i in self.sampled)

    def sampled_index_of(self, name: str) -> int:
        """Index into the SAMPLED vector for parameter ``name`` (KeyError if absent)."""
        names = self.names
        if name not in names:
            raise KeyError(f"parameter {name!r} not found among sampled params {names}")
        return names.index(name)

    def absorber_index(self, name: str) -> int | None:
        """Absorber index parsed from an ``absorber_{i}_...`` name, else None."""
        return _absorber_index(name)


def build_registry(pipeline: AbsorptionPipeline, *, sample_continuum_loc: bool = True,
                   exclude_continuum_coef: bool = False) -> ParamRegistry:
    """Build a ParamRegistry from a pipeline.

    Continuum knot LOCATIONS are sampled by default on the physical wavelength
    axis (each piece an ordered group over its domain — see the module
    docstring); pass ``sample_continuum_loc=False`` to hold them at their
    fitted values. ``exclude_continuum_coef=True`` excludes the knot
    COEFFICIENTS — used when they are analytically marginalized
    (``marginalize_continuum``)."""
    specs = walk_param_specs(pipeline)
    entries = tuple(
        ParamEntry(s.name, s.lo, s.hi, s.uses_log, s.kind, s.logical_kind) for s in specs
    )

    def _keep(e: ParamEntry) -> bool:
        if e.kind == "continuum_loc" and not sample_continuum_loc:
            return False
        if e.kind == "continuum_coef" and exclude_continuum_coef:
            return False
        return True

    sampled = tuple(i for i, e in enumerate(entries) if _keep(e))

    by_piece: dict[int, list[int]] = {}
    for i, e in enumerate(entries):
        if e.kind == "continuum_loc":
            by_piece.setdefault(int(e.name.split("_")[1]), []).append(i)
    loc_groups = tuple(
        LocGroup(entry_indices=tuple(idxs),
                 lo=entries[idxs[0]].lo, hi=entries[idxs[0]].hi)
        for _pi, idxs in sorted(by_piece.items())
    )
    return ParamRegistry(entries=entries, sampled=sampled, loc_groups=loc_groups)
