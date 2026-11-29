"""Ordering constraints (velocity / column density / generic), fully smooth.

Each constraint is enforced by a smooth, invertible **ordered transform** on the
sampling axis (no ``-inf`` rejection): an unconstrained group maps bijectively to
a strictly-increasing sequence within a shared ``[lo, hi]``, with a tractable
triangular log-Jacobian. This keeps acceptance high AND gradients defined, so the
same machinery would serve a gradient-based sampler as well as emcee.

A group shares ONE ``[lo, hi]`` (the transform couples its members). Velocity
groups already share the v window; column groups must share an N range. If
members' axis bounds differ, :func:`resolve_ordering` raises rather than widen
them to the common envelope, which would silently discard a narrower prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .parameters import ParamRegistry

__all__ = [
    "VelocityOrder", "ColumnOrder", "GenericOrder", "OrderedGroup",
    "resolve_ordering",
]

Direction = Literal["increasing", "decreasing"]


@dataclass(frozen=True)
class VelocityOrder:
    """Order the velocities of the listed absorbers.

    Parameters
    ----------
    components : sequence of int or None, default None
        Absorber indices, in the order their ``v`` must increase. None takes
        every absorber with a sampled ``v``, in index order.
    direction : {"increasing", "decreasing"}, default "increasing"
        "decreasing" reverses the listed order.
    """

    components: Sequence[int] | None = None     # None -> all absorbers with a free v
    direction: Direction = "increasing"


@dataclass(frozen=True)
class ColumnOrder:
    """Order the column densities of one ion across the listed absorbers.

    Parameters
    ----------
    ion : str
        Ion name as it appears in the parameter names (``absorber_{i}_N_{ion}``).
    components : sequence of int or None, default None
        Absorber indices, in the order ``N(ion)`` must increase. None takes every
        absorber with a sampled column of that ion, in index order.
    direction : {"increasing", "decreasing"}, default "increasing"
        "decreasing" reverses the listed order.
    """

    ion: str                                    # e.g. "HI"
    components: Sequence[int] | None = None
    direction: Direction = "increasing"


@dataclass(frozen=True)
class GenericOrder:
    """Order an explicit list of sampled parameters.

    Parameters
    ----------
    param_names : sequence of str
        Parameter names (e.g. ``"absorber_2_v"``) in the order they must increase.
        They should share the same bounds on the sampling axis.
    direction : {"increasing", "decreasing"}, default "increasing"
        "decreasing" reverses the listed order.
    """

    param_names: Sequence[str]                  # explicit, in desired (increasing) order
    direction: Direction = "increasing"


@dataclass(frozen=True)
class OrderedGroup:
    """A resolved ordering constraint: sampled indices sharing one axis interval.

    ``indices`` point into the sampled vector in ascending-target order; ``lo`` and
    ``hi`` are the shared bounds on the sampling axis.
    """

    indices: tuple[int, ...]    # into sampled vector, in ascending-target order
    lo: float                   # shared axis lower bound
    hi: float                   # shared axis upper bound


# --- the validated ordered transforms (operate on the AXIS) ---------------------

def ordered_y_to_x_group(yg, lo, hi):
    """Unconstrained ``yg`` -> strictly increasing ``x`` in ``(lo, hi)``.

    Stick-breaking: each element takes the fraction ``expit(y_j)`` of the
    remaining gap between the previous element (``lo`` for the first) and ``hi``.
    """
    z = jax.scipy.special.expit(yg)

    def step(prev, zj):
        xj = prev + (hi - prev) * zj
        return xj, xj

    _, xs = jax.lax.scan(step, lo, z)
    return xs


def ordered_logjac_group(yg, lo, hi):
    """``log|det dx/dy|`` of :func:`ordered_y_to_x_group` (triangular Jacobian)."""
    z = jax.scipy.special.expit(yg)

    # Floor each log argument at a tiny positive value. The cumulative ordered map
    # can drive ``prev`` to within rounding of ``hi`` (so ``hi - prev`` underflows
    # to 0 or a tiny negative), and ``expit`` saturates ``z`` to exactly 0/1 for
    # extreme proposals; un-floored ``jnp.log`` then returns NaN, which emcee
    # rejects with "Probability function returned NaN" rather than rejecting the
    # *sample*. Flooring turns those degenerate proposals into a finite, very
    # negative log-Jacobian (-> rejected), and is a no-op for all in-range inputs.
    _TINY = 1e-300

    def step(prev, zj):
        xj = prev + (hi - prev) * zj
        lj = (jnp.log(jnp.maximum(hi - prev, _TINY))
              + jnp.log(jnp.maximum(zj, _TINY))
              + jnp.log(jnp.maximum(1.0 - zj, _TINY)))
        return xj, lj

    _, ljs = jax.lax.scan(step, lo, z)
    return jnp.sum(ljs)


def ordered_x_to_y_group(xg, lo, hi):
    """Inverse of :func:`ordered_y_to_x_group` (gap fractions clipped to
    ``[1e-9, 1 - 1e-9]``)."""
    prev = jnp.concatenate([jnp.asarray([lo], dtype=xg.dtype), xg[:-1]])
    z = jnp.clip((xg - prev) / (hi - prev), 1e-9, 1 - 1e-9)
    return jnp.log(z / (1 - z))


def plain_logjac_idx(yg, lo, hi):
    """Summed ``log|dx/dy|`` of the independent sigmoid map onto ``(lo, hi)``.

    Used to swap a group's default per-parameter Jacobian for the ordered one.
    """
    sig = jax.scipy.special.expit(yg)
    # Same flooring rationale as ordered_logjac_group: a saturated sigmoid makes
    # log(sig)/log1p(-sig) overflow to -inf (fine) but combined arithmetic can
    # yield NaN; floor to keep this finite and very negative for extreme y.
    _TINY = 1e-300
    return jnp.sum(jnp.log(hi - lo)
                   + jnp.log(jnp.maximum(sig, _TINY))
                   + jnp.log(jnp.maximum(1.0 - sig, _TINY)))


# --- resolution ----------------------------------------------------------------

def _names_for_spec(spec, registry: ParamRegistry) -> list[str]:
    names = registry.names
    if isinstance(spec, GenericOrder):
        return list(spec.param_names)
    if isinstance(spec, VelocityOrder):
        if spec.components is None:
            return [n for n in names if n.endswith("_v")]
        return [f"absorber_{c}_v" for c in spec.components]
    if isinstance(spec, ColumnOrder):
        suffix = f"_N_{spec.ion}"
        if spec.components is None:
            return [n for n in names if n.endswith(suffix)]
        return [f"absorber_{c}{suffix}" for c in spec.components]
    raise TypeError(f"unknown ordering spec {type(spec).__name__}")


def resolve_ordering(specs, registry: ParamRegistry, lo_axis, hi_axis):
    """Return (groups, notes). Members map to SAMPLED indices in constraint order;
    a 'decreasing' spec reverses the order. Group bounds = common axis envelope."""
    lo_axis = np.asarray(lo_axis, float)
    hi_axis = np.asarray(hi_axis, float)
    groups: list[OrderedGroup] = []
    notes: list[str] = []
    seen: set[int] = set()
    for spec in (specs or []):
        names = _names_for_spec(spec, registry)
        try:
            idx = [registry.sampled_index_of(nm) for nm in names]
        except KeyError as e:
            raise ValueError(f"ordering spec {spec!r}: {e}") from None
        if len(idx) < 2:
            notes.append(f"ordering {spec!r}: <2 sampled members -> ignored")
            continue
        direction = getattr(spec, "direction", "increasing")
        if direction == "decreasing":
            idx = idx[::-1]
        overlap = set(idx) & seen
        if overlap:
            raise ValueError(f"ordering groups overlap on sampled index/indices {sorted(overlap)}")
        seen.update(idx)
        los = lo_axis[idx]; his = hi_axis[idx]
        lo_g = float(np.min(los)); hi_g = float(np.max(his))
        if not (np.allclose(los, lo_g) and np.allclose(his, hi_g)):
            # This SILENTLY DISCARDS a narrower per-parameter prior: the ordered
            # transform spans one shared interval, so a member whose bounds were
            # tightened (e.g. by_name={"absorber_0_v": ParamPrior(bounds=...)})
            # gets the widest member's box back. Raise instead of recording a note
            # -- a prior that is quietly ignored is worse than a failed run.
            per = ", ".join(f"{registry.names[i]}=[{lo_axis[i]:g}, {hi_axis[i]:g}]"
                            for i in idx)
            raise ValueError(
                f"ordering {spec!r}: members have differing axis bounds ({per}). "
                f"An ordered group spans ONE shared interval, so the tighter bounds "
                f"would be silently widened to [{lo_g:g}, {hi_g:g}] and any narrower "
                f"prior on a member discarded. Give the members equal bounds, or "
                f"drop the ordering on this group.")
        groups.append(OrderedGroup(indices=tuple(int(i) for i in idx), lo=lo_g, hi=hi_g))
    return tuple(groups), notes
