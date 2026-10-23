"""Per-parameter priors for the MCMC layer.

Two independent things per parameter:
  - the **sampling axis** (log10 for N/T, linear otherwise) is FIXED by the
    pipeline's internal bijector (carried on each :class:`~tahr._params.ParamSpec`
    as ``uses_log``) — changing it would break the axis->raw conversion, so it is
    not user-tunable.
  - the **prior shape**: ``scale="log"``/``"jeffreys"`` -> flat in log (Jeffreys,
    ``p(x) ∝ 1/x``); ``scale="linear"`` -> flat in the physical value. By default
    the prior matches the axis (log for N/T, linear else), which needs no
    correction; a mismatch is applied as a cheap analytic log-prior correction in
    ``problem.py`` (``+ln10·x`` for a log-axis param given a linear prior;
    ``-log(x)`` for a linear-axis positive param given a log prior).

Bounds default to the model's hard bounds (inherited from the fitted pipeline) and
may be overridden per parameter; overrides should lie WITHIN the pipeline bounds
(the axis->raw map uses the pipeline's bijector bounds).

Selectors, increasing precedence: ``by_kind`` < ``by_component`` < ``by_name``.
Logical kinds: ``"N", "v", "T", "b", "fturb", "coef", "loc"`` (derived from the
parameter name).

Separately, :class:`BroadeningPrior` (via ``PriorSpec.broadening``) states a prior
on the DERIVED ``(T, b_NT)`` of a ``turb_frac`` absorber while sampling continues
in ``(b_ref, f_turb)``. That is not a per-parameter prior — it couples two
parameters through a change of variables — so it is carried alongside the
per-index arrays rather than inside them, and applied with the exact Jacobian in
``problem.py``. Unlike everything above, it has a HARD support: zero outside the
stated rectangle, which the sampling box merely encloses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import math
import warnings

import numpy as np

from .._constants import THERMAL_B_COEF
from .parameters import ParamRegistry, _absorber_index

__all__ = ["ParamPrior", "PriorSpec", "ResolvedPriors", "BroadeningPrior"]

Scale = Literal["log", "linear", "jeffreys"]


@dataclass(frozen=True)
class ParamPrior:
    scale: Scale | None = None                      # None -> inherit registry default
    bounds: tuple[float, float] | None = None        # None -> inherit pipeline bounds

    def uses_log(self) -> bool | None:
        if self.scale is None:
            return None
        return self.scale in ("log", "jeffreys")


@dataclass(frozen=True)
class BroadeningPrior:
    """Prior on the DERIVED ``(T, b_NT)`` of a ``TurbFractionBroadening`` absorber.

    Sampling stays in ``(b_ref, f_turb)`` — the geometry that mixes — while the
    prior is stated where it is meaningful. The exact change-of-variables
    Jacobian is applied, so the induced density on ``(T, b_NT)`` is exactly the
    product you asked for (verified by sampling the prior alone and comparing
    histograms; see ``tahr/tests/test_derived_broadening_prior.py``).

    ``bounds`` are required on both: they are the prior's SUPPORT, which is zero
    outside — a rectangle in ``(T, b_NT)`` is a curved region in the sampling
    coordinates and no box can express it. ``scale`` follows ``ParamPrior``
    ("log"/"jeffreys" vs "linear"); ``None`` means log for ``T`` (it spans
    decades) and linear for ``b_NT`` (it reaches 0).
    """

    T: ParamPrior
    b_NT: ParamPrior


@dataclass(frozen=True)
class ResolvedPriors:
    lo_phys: np.ndarray          # box bounds (overridable; should be within pipeline bounds)
    hi_phys: np.ndarray
    axis_log: np.ndarray         # FIXED: sampling axis is log10 (from pipeline bijector)
    prior_log: np.ndarray        # prior shape: flat-in-log (True) vs flat-in-linear (False)
    prior_spec: dict[str, str]   # name -> human-readable description (for diagnostics)
    # DerivedBroadeningPrior terms (fastlike.broadening_prior): plain picklable
    # data, deliberately jax-free so the same objects drive the numpy twin.
    derived_broadening: tuple = ()


@dataclass(frozen=True)
class PriorSpec:
    by_kind: dict[str, ParamPrior] = field(default_factory=dict)
    by_component: dict[int, dict[str, ParamPrior]] = field(default_factory=dict)
    by_name: dict[str, ParamPrior] = field(default_factory=dict)
    # A bare BroadeningPrior applies to every turb_frac absorber (like by_kind);
    # a dict selects components (like by_component).
    broadening: "BroadeningPrior | dict[int, BroadeningPrior] | None" = None

    def _lookup(self, name: str, kind: str, comp: int | None) -> ParamPrior | None:
        if name in self.by_name:
            return self.by_name[name]
        if comp is not None and comp in self.by_component and kind in self.by_component[comp]:
            return self.by_component[comp][kind]
        if kind in self.by_kind:
            return self.by_kind[kind]
        return None

    def resolve(self, registry: ParamRegistry, pipeline=None) -> ResolvedPriors:
        if self.broadening is not None and pipeline is None:
            raise ValueError(
                "PriorSpec.broadening needs the pipeline (for ref_mass_amu and the "
                "broadening kind); call resolve(registry, pipeline).")
        names = registry.names
        kinds = registry.kinds
        pipe_lo = registry.lo_phys
        pipe_hi = registry.hi_phys
        axis_log = registry.uses_log.copy()        # FIXED by the pipeline bijector
        lo = pipe_lo.copy()
        hi = pipe_hi.copy()
        prior_log = axis_log.copy()                # default prior matches the axis
        prior_spec: dict[str, str] = {}
        touched: set[str] = set()      # names an explicit ParamPrior claimed
        for i, name in enumerate(names):
            kind = kinds[i]
            comp = _absorber_index(name)
            p = self._lookup(name, kind, comp)
            if p is not None:
                touched.add(name)
                pl = p.uses_log()
                if pl is not None:
                    prior_log[i] = pl
                if p.bounds is not None:
                    lo[i], hi[i] = float(p.bounds[0]), float(p.bounds[1])
                    # overrides must lie within the pipeline's hard bounds (axis->raw
                    # uses the pipeline bijector); clip + note otherwise.
                    if lo[i] < pipe_lo[i] or hi[i] > pipe_hi[i]:
                        lo[i] = max(lo[i], pipe_lo[i]); hi[i] = min(hi[i], pipe_hi[i])
            if not (lo[i] < hi[i]):
                raise ValueError(f"prior bounds for {name!r} must satisfy lo<hi, got ({lo[i]}, {hi[i]})")
            if prior_log[i] and lo[i] <= 0:
                raise ValueError(f"log/jeffreys prior for {name!r} needs lo>0, got {lo[i]} "
                                 f"(a log prior is invalid for a parameter that can be <=0, e.g. velocity)")
            kindword = "Jeffreys/LogUniform" if prior_log[i] else "Uniform"
            prior_spec[name] = f"{kindword}({lo[i]:g}, {hi[i]:g})"
        derived = ()
        if self.broadening is not None:
            derived = _resolve_broadening(
                self.broadening, registry, pipeline, lo, hi, pipe_lo, pipe_hi,
                prior_log, touched, prior_spec)
        return ResolvedPriors(lo_phys=lo, hi_phys=hi, axis_log=axis_log,
                              prior_log=prior_log, prior_spec=prior_spec,
                              derived_broadening=derived)


def _sampling_box_fill(T_lo, T_hi, bNT_lo, bNT_hi, m, b_lo, b_hi, f_lo, f_hi):
    """Fraction of the sampling box that the physical rectangle actually occupies.

    Measured in the SAMPLING coordinates, because that is what predicts wasted
    proposals — not the area ratio in ``(b_th, b_NT)``, which is a different
    measure and can differ by 25%+ (0.27 vs 0.36 on the production box).

    With ``|d(b_th,b_NT)/d(b_ref,f)| = b/(2*sqrt(f(1-f)))`` the rectangle's area
    in ``(b_ref, f)`` is ``int int 2*b_th*b_NT/(b_th^2+b_NT^2)^{3/2}``, which
    integrates exactly. Checked against a 2500^2 grid to 0.05% (test T4).
    """
    a0, a1 = THERMAL_B_COEF * math.sqrt(T_lo / m), THERMAL_B_COEF * math.sqrt(T_hi / m)
    h = lambda a, b: math.hypot(a, b)                                    # noqa: E731
    area = 2.0 * (h(a1, bNT_lo) - h(a0, bNT_lo) - h(a1, bNT_hi) + h(a0, bNT_hi))
    box = (b_hi - b_lo) * (f_hi - f_lo)
    return area / box if box > 0 else float("nan")


def _resolve_broadening(spec, registry, pipeline, lo, hi, pipe_lo, pipe_hi,
                        prior_log, touched, prior_spec):
    """Turn ``PriorSpec.broadening`` into DerivedBroadeningPrior terms.

    Also NARROWS the sampling box to the enclosure of the stated rectangle: the
    prior is zero outside it anyway, so a wider box would only waste proposals.
    """
    from ..broadening import TurbFractionBroadening, physical_to_turbfrac_box
    from ..fastlike.broadening_prior import build_derived_prior

    absorbers = getattr(pipeline, "absorbers", ())
    if isinstance(spec, dict):
        selected = dict(spec)
        for idx in selected:
            if not 0 <= idx < len(absorbers):
                raise ValueError(
                    f"PriorSpec.broadening: absorber index {idx} out of range "
                    f"(pipeline has {len(absorbers)})")
    else:
        selected = {i: spec for i, a in enumerate(absorbers)
                    if isinstance(a.broadening, TurbFractionBroadening)}
        if not selected:
            raise ValueError(
                "PriorSpec.broadening was given but no absorber uses "
                "TurbFractionBroadening (kind='turb_frac'); a (T, b_NT) prior has "
                "nothing to act on.")

    terms = []
    for i in sorted(selected):
        bp = selected[i]
        br = absorbers[i].broadening
        if not isinstance(br, TurbFractionBroadening):
            raise ValueError(
                f"PriorSpec.broadening[{i}]: absorber {i} uses "
                f"{type(br).__name__}, not TurbFractionBroadening. A (T, b_NT) "
                f"prior only applies to kind='turb_frac' (ThermalBroadening "
                f"already samples T directly).")
        n_b, n_f = f"absorber_{i}_b_ref", f"absorber_{i}_f_turb"
        try:
            i_b, i_f = registry.sampled_index_of(n_b), registry.sampled_index_of(n_f)
        except KeyError as exc:
            raise ValueError(
                f"PriorSpec.broadening[{i}]: {n_b}/{n_f} are not sampled "
                f"(freeze=('b',) removes both), so a (T, b_NT) prior has nothing "
                f"to act on.") from exc
        clash = sorted(touched & {n_b, n_f})
        if clash:
            raise ValueError(
                f"PriorSpec.broadening[{i}] conflicts with an explicit prior on "
                f"{', '.join(clash)}. The (b_ref, f_turb) box is derived from the "
                f"T/b_NT bounds — remove the by_kind/by_name entry for 'b'.")

        T_log = bp.T.uses_log()
        T_log = True if T_log is None else bool(T_log)          # T spans decades
        b_log = bp.b_NT.uses_log()
        b_log = False if b_log is None else bool(b_log)         # b_NT reaches 0
        if bp.T.bounds is None or bp.b_NT.bounds is None:
            raise ValueError(
                f"PriorSpec.broadening[{i}]: both T and b_NT need explicit bounds "
                f"— they are the prior's support, which cannot be inherited from "
                f"the (b_ref, f_turb) box.")
        T_lo, T_hi = float(bp.T.bounds[0]), float(bp.T.bounds[1])
        bNT_lo, bNT_hi = float(bp.b_NT.bounds[0]), float(bp.b_NT.bounds[1])
        if T_log and T_lo <= 0:
            raise ValueError(f"PriorSpec.broadening[{i}]: a log prior on T needs lo > 0, "
                             f"got {T_lo}")
        if b_log and bNT_lo <= 0:
            raise ValueError(f"PriorSpec.broadening[{i}]: a log prior on b_NT needs lo > 0, "
                             f"got {bNT_lo} (use scale='linear' to include b_NT = 0)")

        m = float(br.ref_mass_amu)
        (b_lo, b_hi), (f_lo, f_hi) = physical_to_turbfrac_box((T_lo, T_hi),
                                                              (bNT_lo, bNT_hi), m)
        clipped = (b_lo < pipe_lo[i_b] or b_hi > pipe_hi[i_b]
                   or f_lo < pipe_lo[i_f] or f_hi > pipe_hi[i_f])
        lo[i_b], hi[i_b] = max(b_lo, pipe_lo[i_b]), min(b_hi, pipe_hi[i_b])
        lo[i_f], hi[i_f] = max(f_lo, pipe_lo[i_f]), min(f_hi, pipe_hi[i_f])
        if clipped:
            warnings.warn(
                f"PriorSpec.broadening[{i}]: the (T, b_NT) prior implies "
                f"b_ref in ({b_lo:.3g}, {b_hi:.3g}), f_turb in ({f_lo:.3g}, {f_hi:.3g}), "
                f"but the model's hard bounds are b_ref ({pipe_lo[i_b]:.3g}, "
                f"{pipe_hi[i_b]:.3g}) — the prior is being truncated by the model box. "
                f"Widen the absorber's bounds (ideally by stating them as "
                f"bounds={{'T':..., 'b_NT':...}}).", stacklevel=3)
        if not (lo[i_b] < hi[i_b] and lo[i_f] < hi[i_f]):
            raise ValueError(
                f"PriorSpec.broadening[{i}]: the derived box is empty after "
                f"clipping into the model's hard bounds; widen the absorber bounds.")
        # the baseline must stay flat on the axis: the derived term IS the prior
        prior_log[i_b] = prior_log[i_f] = False

        fill = _sampling_box_fill(T_lo, T_hi, bNT_lo, bNT_hi, m,
                                  lo[i_b], hi[i_b], lo[i_f], hi[i_f])
        terms.append(build_derived_prior(
            absorber=i, i_b_ref=i_b, i_f_turb=i_f, ref_mass_amu=m,
            thermal_b_coef=THERMAL_B_COEF, T_log=T_log, T_lo=T_lo, T_hi=T_hi,
            bNT_log=b_log, bNT_lo=bNT_lo, bNT_hi=bNT_hi, fill_fraction=fill))
        tw = "Jeffreys/LogUniform" if T_log else "Uniform"
        bw = "Jeffreys/LogUniform" if b_log else "Uniform"
        prior_spec[f"absorber_{i}_T(derived)"] = (
            f"{tw}({T_lo:g}, {T_hi:g}) K via (b_ref, f_turb), box fill {fill:.2f}")
        prior_spec[f"absorber_{i}_b_NT(derived)"] = (
            f"{bw}({bNT_lo:g}, {bNT_hi:g}) km/s via (b_ref, f_turb)")
    return tuple(terms)
