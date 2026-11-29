"""Soft constraints appended as extra residual rows in :func:`tahr.least_squares_fit`.

Why this exists: the least-squares fit sums optical depth over absorbers
(``AbsorptionPipeline.__call__``), so its residual is **exactly invariant under
relabelling components**. Two labellings are equally optimal and the fit lands
wherever the initial guess takes it — which is why the same model can come back
with ``absorber_0`` at v = +44.5 in one run and v = +9.8 in the next. Note the
MCMC does NOT share this: ``build_problem`` defaults to ``ordering="auto"``,
which quietly applies a ``VelocityOrder`` the LM never had.

Ordering alone does not express everything worth asserting, though. "The
component with more Na I must also have more H I" is a statement about two
different ions ranking the same way, and it is exactly the kind of physics that a
flat direction in the likelihood will otherwise resolve arbitrarily: Na I traces
dense neutral gas, so the Na I-bearing component should carry the H I.

These are SOFT constraints — extra rows in the residual vector, in the spirit of
the Gaussian prior rows the VarPro branch already appends for continuum
coefficients. A satisfied constraint contributes exactly zero, so it adds no cost
and no curvature at a compliant optimum; report the delta in cost against an
unconstrained fit and a constraint that is fighting the data shows up as a large
one rather than hiding.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .bijectors import log_bounded, log_bounded_inv
from .mcmc.ordering import ordered_x_to_y_group, ordered_y_to_x_group

__all__ = ["ColumnCoupling", "ColumnRank", "constraint_rows", "binding_threshold",
           "apply_reparameterizations", "invert_reparameterizations"]

_LN10 = 2.302585092994046
# logit(0.01) / logit(0.99): the widest seed range whose sigmoid gradient
# (z*(1-z) >= 0.0099) is still usable by a gradient-based optimizer.
_SEED_CLIP_LO = -4.59511985013459
_SEED_CLIP_HI = 4.59511985013459


def _log10_column(absorber, ion: str, where: str):
    """log10 N for one ion of one absorber, through the fitted bijector."""
    ions = tuple(absorber.distinct_ions)
    if ion not in ions:
        raise ValueError(f"{where}: ion {ion!r} is not in this absorber "
                         f"(has {ions}); a coupling can only reference ions the "
                         f"absorber actually models.")
    j = ions.index(ion)
    # per-ion bounds differ, so this must be indexed, not vectorised over a pair
    n_lin = log_bounded(absorber.N_raw_per_ion[j],
                        jnp.asarray(absorber.N_lo_per_ion)[j],
                        jnp.asarray(absorber.N_hi_per_ion)[j])
    return jnp.log(n_lin) / _LN10


@dataclass(frozen=True)
class ColumnCoupling:
    """Require two ions to rank the same way (or oppositely) across components.

    ``strength`` is the residual weight per dex²; the LM squares these rows, so
    the penalty is ``strength² · relu(·)²``. That is C¹ everywhere — unlike a
    ``sqrt`` hinge, whose infinite derivative at zero upsets Levenberg-Marquardt.

    The penalty scales with the product of the two log contrasts, deliberately: a
    confidently ranked tracer constrains more firmly than an ambiguous one, and a
    pair that barely differ are barely pushed.
    """

    ion_a: str
    ion_b: str
    components: tuple[int, ...] | None = None      # default: every absorber
    direction: str = "same"                        # "same" | "opposite"
    strength: float = 3.0                          # absolute; see `relative`
    margin: float = 0.0                            # dex of required separation
    relative: bool = False                         # scale `strength` by r_min

    def __post_init__(self):
        if self.direction not in ("same", "opposite"):
            raise ValueError(f"direction must be 'same' or 'opposite', "
                             f"got {self.direction!r}")
        if self.strength <= 0:
            raise ValueError(f"strength must be > 0, got {self.strength}")
        if self.margin < 0:
            raise ValueError(f"margin must be >= 0 dex, got {self.margin}")

    def scaled_strength(self, r_min: float) -> float:
        """`strength` in absolute terms, given this fit's binding threshold.

        With ``relative=True``, ``strength`` is a multiple of ``r_min`` -- the
        smallest residual LM can still notice. Below it the penalty is invisible
        and the fit stops with the constraint unmet, which is precisely how a
        hand-tuned value silently goes wrong when the dataset changes size.
        """
        return float(self.strength) * float(r_min) if self.relative else float(self.strength)

    def residual_rows(self, pipeline, r_min: float = 1.0) -> jnp.ndarray:
        """Penalty rows for ``pipeline``: one per pair of the selected components.

        For components ``i < j`` with log-column contrasts ``d_a = log10 N_a,i -
        log10 N_a,j`` and ``d_b`` likewise, the row is
        ``strength * max(margin * |d_a| - s * d_a * d_b, 0)`` with ``s = +1`` for
        ``direction="same"`` and ``-1`` for ``"opposite"``: zero when the two ions
        rank the pair the required way by at least ``margin`` dex in ``ion_b``.

        Parameters
        ----------
        pipeline : AbsorptionPipeline or JointPipeline
            Model whose ``absorbers`` are read; each selected absorber must model
            both ions.
        r_min : float, default 1.0
            The fit's binding threshold (:func:`binding_threshold`); used only when
            ``relative=True`` (see :meth:`scaled_strength`).

        Returns
        -------
        jax array, shape ``(n_pairs,)``
            Empty when fewer than two components are selected.
        """
        absorbers = pipeline.absorbers
        comps = (tuple(range(len(absorbers))) if self.components is None
                 else tuple(self.components))
        for i in comps:
            if not 0 <= i < len(absorbers):
                raise ValueError(f"ColumnCoupling({self.ion_a}, {self.ion_b}): "
                                 f"component {i} out of range "
                                 f"(pipeline has {len(absorbers)} absorbers)")
        if len(comps) < 2:
            return jnp.zeros((0,))
        where = f"ColumnCoupling({self.ion_a!r}, {self.ion_b!r})"
        sign = 1.0 if self.direction == "same" else -1.0
        strength = self.scaled_strength(r_min)
        rows = []
        for m, i in enumerate(comps):
            for j in comps[m + 1:]:
                d_a = (_log10_column(absorbers[i], self.ion_a, where)
                       - _log10_column(absorbers[j], self.ion_a, where))
                d_b = (_log10_column(absorbers[i], self.ion_b, where)
                       - _log10_column(absorbers[j], self.ion_b, where))
                # Zero when the rankings agree by at least `margin` dex, growing
                # with the product of the contrasts when they do not.
                #
                # Why margin exists: the squared hinge has ZERO gradient at its
                # own boundary, so with margin=0 the fit converges to "exactly
                # tied" and never strictly past it -- and when the penalty is
                # small next to the likelihood, LM's ftol test stops it short of
                # even that. Measured on a two-component fit: margin=0, strength=3
                # took an 18.9x BACKWARDS N(HI) split down to 1.03x backwards and
                # stopped there, because the penalty was 4e-6 of the total loss.
                need = self.margin * jnp.abs(d_a)
                rows.append(strength * jnp.maximum(need - sign * d_a * d_b, 0.0))
        return jnp.stack(rows)


def binding_threshold(n_px: int, ftol: float) -> float:
    """Smallest penalty residual LM can still see: ``sqrt(2*ftol*loss)``.

    LM stops on a RELATIVE loss change, so a row of magnitude ``r`` matters only if
    ``0.5*r^2 > ftol*loss``. Taking the chi2/dof ~ 1 scale ``loss ~ 0.5*n_px`` gives
    ``r_min ~ sqrt(ftol*n_px)`` -- 0.21 at 4363 px, 0.45 at 20k, 1.0 at 100k. This
    is why a hand-tuned `strength` does not transfer between datasets; it is also
    why an exact constraint (see :class:`ColumnRank`) is preferable where one exists.
    """
    return float(np.sqrt(max(ftol, 0.0) * max(int(n_px), 1)))


def constraint_rows(constraints, pipeline, r_min: float = 1.0) -> jnp.ndarray:
    """Concatenate every constraint's rows; empty array when there are none."""
    if not constraints:
        return jnp.zeros((0,))
    parts = [c.residual_rows(pipeline, r_min) for c in constraints
             if hasattr(c, "residual_rows")]
    parts = [p for p in parts if p.size > 0]
    return jnp.concatenate(parts) if parts else jnp.zeros((0,))


@dataclass(frozen=True)
class ColumnRank:
    """Force several ions to rank IDENTICALLY across components -- exactly.

    This is a reparameterization, not a penalty: the listed columns are produced by
    a strictly-increasing map, so an out-of-order state is not merely expensive, it
    is unreachable. There is no ``strength``, no ``margin``, and nothing to tune.

    That matters because the penalty version could not be made reliable. A squared
    hinge has zero gradient at its own boundary, and LM stops when the relative loss
    change falls below ``ftol`` -- so a penalty row is invisible unless it exceeds
    ``r_min = sqrt(2*ftol*loss) ~ sqrt(ftol*n_px)``, which scales with the DATASET.
    A ``strength`` tuned on 4363 px is wrong at 20k px by sqrt(20000/4363).

    The elements named here stop being column densities and become SEEDS for the
    ordered map. ``physical_summary`` applies the same map before reporting, so the
    numbers it prints are still columns.

    The map is ``ordered_y_to_x_group`` (tahr/mcmc/ordering.py), which the sampler
    already uses for exactly this. It places each value a sigmoid fraction of the
    way from the previous one to the upper bound, which stays well conditioned when
    the columns cluster inside a box spanning many decades -- the usual case, and
    the one where a spacing-based map like ``monotone_increasing`` would need
    extreme seeds.

    ``components`` are in ASCENDING column order: components[0] is the poorest in
    every listed ion, components[-1] the richest.
    """

    ions: tuple[str, ...]
    components: tuple[int, ...] | None = None      # default: every absorber

    def __post_init__(self):
        if len(self.ions) < 1:
            raise ValueError("ColumnRank needs at least one ion")

    def _slots(self, pipeline, ion):
        comps = (tuple(range(len(pipeline.absorbers))) if self.components is None
                 else tuple(self.components))
        if len(comps) < 2:
            return comps, None
        out = []
        for i in comps:
            if not 0 <= i < len(pipeline.absorbers):
                raise ValueError(f"ColumnRank: component {i} out of range "
                                 f"(pipeline has {len(pipeline.absorbers)} absorbers)")
            a = pipeline.absorbers[i]
            ions = tuple(a.distinct_ions)
            if ion not in ions:
                raise ValueError(f"ColumnRank: ion {ion!r} is not in absorber {i} "
                                 f"(has {ions})")
            out.append((i, ions.index(ion)))
        los = {float(pipeline.absorbers[i].N_lo_per_ion[j]) for i, j in out}
        his = {float(pipeline.absorbers[i].N_hi_per_ion[j]) for i, j in out}
        if len(los) != 1 or len(his) != 1:
            raise ValueError(
                f"ColumnRank: ion {ion!r} has different N bounds across components "
                f"({sorted(los)} / {sorted(his)}). The ordered map needs one shared "
                f"interval -- give the ion the same bounds on every component.")
        return out, (los.pop(), his.pop())

    @staticmethod
    def _rewrite(pipeline, updates):
        """Apply ``{(absorber, ion_slot): value}`` -- one tree_at per absorber.

        eqx.tree_at addresses NODES, not array elements, so each absorber's whole
        ``N_raw_per_ion`` leaf is rebuilt with ``.at[j].set(...)``. Batching by
        absorber also keeps this correct when several ions touch the same one.
        """
        by_absorber: dict[int, dict[int, object]] = {}
        for (i, j), val in updates.items():
            by_absorber.setdefault(i, {})[j] = val
        for i, per_ion in by_absorber.items():
            arr = pipeline.absorbers[i].N_raw_per_ion
            for j, val in per_ion.items():
                arr = arr.at[j].set(val)
            pipeline = eqx.tree_at(
                lambda q, i=i: q.absorbers[i].N_raw_per_ion, pipeline, replace=arr)
        return pipeline

    def invert(self, pipeline):
        """Exact inverse of :meth:`apply` -- real columns back to seeds.

        Callers never see seeds: ``least_squares_fit`` inverts on the way in and
        applies on the way out, so the pipeline it takes and the pipeline it
        returns both hold genuine column densities and both reproduce the model.

        An input whose columns are already out of order is projected onto the
        nearest feasible (ascending) state rather than rejected -- ``z`` is clipped
        inside ``ordered_x_to_y_group`` -- which is exactly what a deliberately
        wrong starting guess should do.
        """
        updates = {}
        for ion in self.ions:
            slots, bounds = self._slots(pipeline, ion)
            if bounds is None:
                continue
            n_lo, n_hi = bounds
            cols = jnp.stack([
                log_bounded(pipeline.absorbers[i].N_raw_per_ion[j],
                            jnp.asarray(pipeline.absorbers[i].N_lo_per_ion)[j],
                            jnp.asarray(pipeline.absorbers[i].N_hi_per_ion)[j])
                for i, j in slots])
            # SORT before inverting. ordered_x_to_y_group clips z to 1e-9 for a
            # descending input, which drives the seed to sigmoid ~ 1e-9 -- a region
            # with no gradient, where LM then sits with every column collapsed onto
            # the first one. Sorting reassigns the same values across components
            # (harmless for a starting guess, and it IS the requested ranking),
            # and yields a well-conditioned interior seed instead.
            seeds = ordered_x_to_y_group(jnp.sort(jnp.log(cols)),
                                         math.log(n_lo), math.log(n_hi))
            # CLIP INTO A LIVE REGION. ordered_x_to_y_group floors z at 1e-9, so a
            # TIED input -- which is the norm, since build_absorber_components gives
            # every component the same N_initial -- inverts to seed ~ -20.7 where the
            # sigmoid gradient is ~1e-9. LM then cannot separate the columns at all
            # and converges with every ranked ion collapsed onto one value, which
            # looks exactly like "the data reject this ordering" but is purely an
            # artifact of the starting point. z in [0.01, 0.99] keeps the gradient
            # >= 0.0099. Only degenerate/near-tied inputs are touched; a start with
            # real spread inverts well inside this range and round-trips exactly.
            seeds = jnp.clip(seeds, _SEED_CLIP_LO, _SEED_CLIP_HI)
            for k, ij in enumerate(slots):
                updates[ij] = seeds[k]
        return self._rewrite(pipeline, updates)

    def apply(self, pipeline):
        """Return ``pipeline`` with the listed columns replaced by ordered values."""
        updates = {}
        for ion in self.ions:
            slots, bounds = self._slots(pipeline, ion)
            if bounds is None:
                continue                       # fewer than 2 components: nothing to order
            n_lo, n_hi = bounds
            seeds = jnp.stack([pipeline.absorbers[i].N_raw_per_ion[j] for i, j in slots])
            log_n = ordered_y_to_x_group(seeds, math.log(n_lo), math.log(n_hi))
            raw = log_bounded_inv(jnp.exp(log_n), n_lo, n_hi)
            for k, ij in enumerate(slots):
                updates[ij] = raw[k]
        return self._rewrite(pipeline, updates)


def apply_reparameterizations(constraints, pipeline):
    """Apply every constraint that rewrites the model (as opposed to adding rows)."""
    for c in constraints or ():
        if hasattr(c, "apply"):
            pipeline = c.apply(pipeline)
    return pipeline


def invert_reparameterizations(constraints, pipeline):
    """Inverse of :func:`apply_reparameterizations`, in reverse order."""
    for c in reversed(tuple(constraints or ())):
        if hasattr(c, "invert"):
            pipeline = c.invert(pipeline)
    return pipeline
