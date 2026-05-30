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
Logical kinds: ``"N", "v", "T", "b", "coef"`` (derived from the parameter name).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .parameters import ParamRegistry, _absorber_index

__all__ = ["ParamPrior", "PriorSpec", "ResolvedPriors"]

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
class ResolvedPriors:
    lo_phys: np.ndarray          # box bounds (overridable; should be within pipeline bounds)
    hi_phys: np.ndarray
    axis_log: np.ndarray         # FIXED: sampling axis is log10 (from pipeline bijector)
    prior_log: np.ndarray        # prior shape: flat-in-log (True) vs flat-in-linear (False)
    prior_spec: dict[str, str]   # name -> human-readable description (for diagnostics)


@dataclass(frozen=True)
class PriorSpec:
    by_kind: dict[str, ParamPrior] = field(default_factory=dict)
    by_component: dict[int, dict[str, ParamPrior]] = field(default_factory=dict)
    by_name: dict[str, ParamPrior] = field(default_factory=dict)

    def _lookup(self, name: str, kind: str, comp: int | None) -> ParamPrior | None:
        if name in self.by_name:
            return self.by_name[name]
        if comp is not None and comp in self.by_component and kind in self.by_component[comp]:
            return self.by_component[comp][kind]
        if kind in self.by_kind:
            return self.by_kind[kind]
        return None

    def resolve(self, registry: ParamRegistry) -> ResolvedPriors:
        names = registry.names
        kinds = registry.kinds
        pipe_lo = registry.lo_phys
        pipe_hi = registry.hi_phys
        axis_log = registry.uses_log.copy()        # FIXED by the pipeline bijector
        lo = pipe_lo.copy()
        hi = pipe_hi.copy()
        prior_log = axis_log.copy()                # default prior matches the axis
        prior_spec: dict[str, str] = {}
        for i, name in enumerate(names):
            kind = kinds[i]
            comp = _absorber_index(name)
            p = self._lookup(name, kind, comp)
            if p is not None:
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
        return ResolvedPriors(lo_phys=lo, hi_phys=hi, axis_log=axis_log,
                              prior_log=prior_log, prior_spec=prior_spec)
