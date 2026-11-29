"""Fitted wavelength-scale (wavecal) corrections over observed-wavelength ranges.

Instrumental wavelength calibration is not perfect, and for some instruments it is
not even measurable to the precision a fit needs. FUSE is the motivating case: it
carries no onboard wavelength lamp, and CalFUSE explicitly does not correct the
absolute mirror offset or long-term detector drifts, so the residual per-segment
zero points are of order 10-30 km/s and vary across the band.

Rather than asserting a correction, a :class:`WaveOffset` makes it a fitted
parameter. Each offset owns an observed-wavelength range and one velocity
``dv``; inside that range the absorber optical depth is evaluated at
``lambda * (1 + dv / c)``. The continuum and the LSF stay on the observed
wavelengths — the wavecal error is in the wavelength assigned to a pixel, not in
the instrument's throughput or resolution.

Identifiability: a ``dv`` whose range contains *every* transition of an absorber is
exactly degenerate with that absorber's own ``v``. Offsets are only identified when
some of an absorber's lines fall outside the range — e.g. a FUSE-only offset in a
joint FUSE + COS fit, where the COS lines pin the absorber velocity.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._constants import C_KMS
from ._params import ParamSpec
from .bijectors import bounded, bounded_inv

__all__ = ["WaveOffset", "build_wave_offset", "apply_wave_offsets"]

_DEFAULT_DV_BOUNDS = (-60.0, 60.0)


class WaveOffset(eqx.Module):
    """One fitted velocity offset applied over an observed-wavelength range.

    ``name`` must end in ``_dv``: the MCMC layer's automatic velocity ordering
    selects parameters by a ``_v`` suffix (``tahr.mcmc.ordering``), and an offset
    is not an absorber velocity. It must also not start with ``absorber_``, which
    ``PriorSpec.by_component`` parses as an absorber index.
    """

    dv_raw: jax.Array
    lo_aa: float = eqx.field(static=True)
    hi_aa: float = eqx.field(static=True)
    dv_lo: float = eqx.field(static=True)
    dv_hi: float = eqx.field(static=True)
    name: str = eqx.field(static=True)

    def dv_kms(self) -> jax.Array:
        """The current offset in km/s (through the bounded bijector)."""
        return bounded(self.dv_raw, self.dv_lo, self.dv_hi)

    def factor(self, wavelengths_aa: jax.Array) -> jax.Array:
        """Multiplicative wavelength factor: ``1 + dv/c`` inside the range, else 1.

        A pure function of wavelength VALUE, never of pixel index — the pipeline is
        evaluated on several different grids (full spectrum, LSF chunks, window
        subsets) and an index-based rule would disagree between them.
        """
        inside = (wavelengths_aa >= self.lo_aa) & (wavelengths_aa <= self.hi_aa)
        return jnp.where(inside, 1.0 + self.dv_kms() / C_KMS, 1.0)

    def param_specs(self, *, index: int) -> list[ParamSpec]:
        """One :class:`~tahr._params.ParamSpec` named ``self.name`` (linear axis, kind
        ``"wave_offset"``, not freezable); ``index`` is this offset's position in
        the pipeline's ``wave_offsets``."""
        return [ParamSpec(
            self.name, float(self.dv_raw), float(self.dv_lo), float(self.dv_hi),
            uses_log=False, kind="wave_offset", logical_kind="dv", freeze_key=None,
            select=lambda p, i=index: p.wave_offsets[i].dv_raw,
        )]


def apply_wave_offsets(wavelengths_aa: jax.Array, wave_offsets) -> jax.Array:
    """Wavelengths at which to evaluate optical depth, given a set of offsets.

    Ranges are expected to be disjoint; overlapping ranges compose multiplicatively.
    """
    if not wave_offsets:
        return wavelengths_aa
    out = wavelengths_aa
    for off in wave_offsets:
        out = out * off.factor(wavelengths_aa)
    return out


def build_wave_offset(name: str, lo_aa: float, hi_aa: float, *,
                      dv_init: float = 0.0, dv_bounds=_DEFAULT_DV_BOUNDS) -> WaveOffset:
    """Construct a :class:`WaveOffset` from physical values.

    ``dv_init`` and ``dv_bounds`` are in km/s.
    """
    if not name.endswith("_dv"):
        raise ValueError(f"wave-offset name must end in '_dv', got {name!r}")
    if name.startswith("absorber_"):
        raise ValueError(f"wave-offset name must not start with 'absorber_', got {name!r}")
    lo, hi = float(dv_bounds[0]), float(dv_bounds[1])
    if not lo < hi:
        raise ValueError(f"dv_bounds must be increasing, got {dv_bounds}")
    if not lo < float(dv_init) < hi:
        raise ValueError(f"dv_init {dv_init} outside dv_bounds {dv_bounds}")
    if not float(lo_aa) < float(hi_aa):
        raise ValueError(f"wavelength range must be increasing, got ({lo_aa}, {hi_aa})")
    return WaveOffset(
        dv_raw=jnp.asarray(float(bounded_inv(np.float64(dv_init), lo, hi))),
        lo_aa=float(lo_aa), hi_aa=float(hi_aa), dv_lo=lo, dv_hi=hi, name=str(name),
    )
