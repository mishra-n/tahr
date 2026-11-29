"""From sampled cloud parameters to predicted ionic columns (and derived quantities).

A :class:`Phase` is one Cloudy cloud: its free grid axes (``logZ, lognH, logNHI`` by
default), fixed axes, and optional relative-abundance offsets. The grid is a scaled-solar
metallicity grid, and an offset ``[X/ref]`` is a constant dex shift applied to every ion of
element ``X`` after interpolation (valid while the metals do not change the ionization
structure, i.e. the optically thin regime). A phase can also carry an abundance pattern
(:mod:`tahr.cloudy.patterns`): a further element-dependent shift with its own parameters,
priors and derived quantities.

A :class:`CloudModel` holds several phases and a ``mapping`` from observed component
labels to the phases whose columns are summed (linearly) to predict that component. It
evaluates, for a batch of parameter vectors ``theta (B, n)``:

* ``predict(theta) -> (B, n_keys)`` log N for the ``keys`` = ``[(component, ion), ...]``;
* ``log_prior(theta) -> (B,)`` the box plus inequalities and derived-quantity priors
  (cloud length caps, total length cap, Jeans length) and Gaussian priors (offsets, log U);
* ``derived(theta) -> {name: (B,)}`` per-phase log T, log U, log N_H, log L (kpc),
  log M (M_sun), log P/k and the totals.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .derived import log_jeans_length_kpc, log_length_kpc, log_mass_msun, log_phi_over_c, log_pressure_k, log_sum10
from .interp import GridInterpolator
from .observations import SystemObs
from .patterns import AbundancePattern, BoundPattern
from .species import element_of

__all__ = ["Phase", "CloudModel", "parse_inequality"]

_INEQ_RE = re.compile(r"^\s*(\S+)\s*(<=|>=|<|>)\s*(\S+)\s*$")
_OPS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}


def parse_inequality(text: str) -> tuple[str, str, str]:
    m = _INEQ_RE.match(text)
    if m is None:
        raise ValueError(f"cannot parse inequality {text!r} (expected 'a < b', 'a >= b', ...)")
    return m.group(1), m.group(2), m.group(3)


@dataclass(frozen=True)
class Phase:
    """One Cloudy cloud.

    ``free``: grid axes sampled for this phase (any grid axis not listed must be in
    ``fixed``); ``bounds`` overrides the grid box per axis; ``offsets`` maps an element to
    the bounds of a free ``[X/ref]`` offset in dex; ``fixed_offsets`` are constant shifts;
    ``offset_gaussian`` adds a Gaussian prior (mu, sigma) on a free offset. ``logU_gaussian``
    (mu, sigma) adds a Gaussian prior on ``log U = log(phi(z)/c) - log n_H`` (the grid's own U at
    the model's z, :func:`~tahr.cloudy.derived.log_phi_over_c`); ``lognH`` must be free.

    ``abundance_pattern`` (:class:`~tahr.cloudy.patterns.AbundancePattern`) adds an element-dependent
    shift of the interpolated columns, applied before the offsets. It can bring its own sampled parameters
    (``{label}_<name>``, placed after the phase's offsets), prior terms and derived quantities. It can
    also replace the reference element and rename the free offsets. See :mod:`tahr.cloudy.patterns` for
    the hook order.
    """

    label: str
    free: tuple[str, ...] = ("logZ", "lognH", "logNHI")
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    fixed: Mapping[str, float] = field(default_factory=dict)
    offsets: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    fixed_offsets: Mapping[str, float] = field(default_factory=dict)
    offset_gaussian: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    reference: str = "Si"
    logU_gaussian: tuple[float, float] | None = None
    abundance_pattern: AbundancePattern | None = None

    def __post_init__(self) -> None:
        pattern = self.abundance_pattern
        if pattern is not None:
            if not isinstance(pattern, AbundancePattern):
                raise TypeError(f"phase {self.label}: abundance_pattern must implement "
                                f"tahr.cloudy.patterns.AbundancePattern, got {type(pattern).__name__}")
            if pattern.reference is not None:
                object.__setattr__(self, "reference", pattern.reference)
            pattern.validate(self)
        if not re.match(r"^[A-Za-z0-9_+\-]+$", self.label):
            raise ValueError(f"phase label {self.label!r} must be alphanumeric/underscore")
        object.__setattr__(self, "free", tuple(self.free))
        object.__setattr__(self, "bounds", {k: (float(v[0]), float(v[1])) for k, v in dict(self.bounds).items()})
        object.__setattr__(self, "fixed", {k: float(v) for k, v in dict(self.fixed).items()})
        object.__setattr__(self, "offsets", {k: (float(v[0]), float(v[1])) for k, v in dict(self.offsets).items()})
        object.__setattr__(self, "fixed_offsets", {k: float(v) for k, v in dict(self.fixed_offsets).items()})
        object.__setattr__(self, "offset_gaussian", {k: (float(v[0]), float(v[1])) for k, v in dict(self.offset_gaussian).items()})
        if self.logU_gaussian is not None:
            mu, sig = (float(v) for v in self.logU_gaussian)
            if not sig > 0:
                raise ValueError(f"phase {self.label}: logU_gaussian sigma must be > 0, got {sig}")
            if "lognH" not in self.free:
                raise ValueError(f"phase {self.label}: a logU_gaussian prior needs lognH free")
            object.__setattr__(self, "logU_gaussian", (mu, sig))
        for el in list(self.offsets) + list(self.fixed_offsets):
            if el == self.reference:
                raise ValueError(f"the reference element {el!r} cannot carry an offset")

    def offset_name(self, element: str) -> str:
        if self.abundance_pattern is not None:
            name = self.abundance_pattern.offset_name(self.label, element)
            if name is not None:
                return name
        return f"{self.label}_[{element}/{self.reference}]"

    def to_dict(self) -> dict[str, Any]:
        out = {
            "label": self.label, "free": list(self.free), "bounds": {k: list(v) for k, v in self.bounds.items()},
            "fixed": dict(self.fixed), "offsets": {k: list(v) for k, v in self.offsets.items()},
            "fixed_offsets": dict(self.fixed_offsets),
            "offset_gaussian": {k: list(v) for k, v in self.offset_gaussian.items()}, "reference": self.reference,
            "logU_gaussian": list(self.logU_gaussian) if self.logU_gaussian is not None else None,
        }
        if self.abundance_pattern is not None:
            out.update(self.abundance_pattern.spec_entries())
        return out


class CloudModel:
    """Map sampled cloud parameters to predicted ionic columns, priors and derived quantities.

    Holds one or more :class:`Phase` objects evaluated on one
    :class:`~tahr.cloudy.interp.GridInterpolator`. The sampled vector holds, phase by
    phase, the free axes (``{label}_{axis}``), the element offsets (``{label}_[X/ref]``)
    and any abundance-pattern parameters, minus the tied names (``ties``). Every method
    takes a batch ``theta`` of shape ``(B, n_params)``.

    Parameters
    ----------
    interp : GridInterpolator
        The grid; each of its axes must be free or fixed in every phase.
    phases : sequence of Phase
        The clouds; their labels must be unique.
    keys : sequence of (str, str), optional
        The ``(component, ion)`` columns to predict. Default: ``obs.keys()`` when ``obs``
        is given, else every (phase label, grid species) pair.
    obs : SystemObs, optional
        Used only to set the default ``keys``.
    mapping : mapping of str to sequence of str, optional
        Observed component -> the phases whose columns are summed (linearly) to predict
        it. Default: each component maps to the phase with the same label.
    ties : mapping of str to str, optional
        ``{a: b}`` removes parameter ``a`` from the sampled vector and sets it equal to
        ``b``. Chained ties are refused.
    inequalities : sequence of str, default ()
        Order constraints between parameters, e.g. ``"cool_lognH > warm_lognH"``
        (``<``, ``<=``, ``>``, ``>=``); samples that break one get log prior ``-inf``.
    max_length_kpc : float or mapping of str to float, optional
        Cap (kpc) on each phase's line-of-sight length ``N_H / n_H``; a mapping caps
        phases by label. Needs the grid extra ``logNH_total``.
    total_max_length_kpc : float, optional
        Cap (kpc) on the summed length of all phases.
    jeans : bool, default False
        Require each phase's length to be at most its Jeans length (needs the grid
        extras ``logNH_total`` and ``logT``).
    predict_ions : sequence of str, default ()
        Ions added to ``keys`` for every component already there (predicted, e.g. for
        reporting, whether or not they are observed).

    Attributes
    ----------
    param_names : tuple of str
        Names of the sampled parameters, in ``theta`` column order.
    bounds : ndarray, shape (n_params, 2)
        Box of each sampled parameter: the phase's ``bounds`` intersected with the grid.
    keys : list of (str, str)
        The predicted ``(component, ion)`` pairs, in column order.

    Notes
    -----
    :meth:`predict` returns log N ``(B, n_keys)`` (NaN rows outside the grid),
    :meth:`log_prior` the box, inequalities, Gaussian priors and length caps (``-inf``
    where violated), and :meth:`derived` per-phase and total derived quantities.
    """

    def __init__(
        self,
        interp: GridInterpolator,
        phases: Sequence[Phase],
        *,
        keys: Sequence[tuple[str, str]] | None = None,
        obs: SystemObs | None = None,
        mapping: Mapping[str, Sequence[str]] | None = None,
        ties: Mapping[str, str] | None = None,
        inequalities: Sequence[str] = (),
        max_length_kpc: float | Mapping[str, float] | None = None,
        total_max_length_kpc: float | None = None,
        jeans: bool = False,
        predict_ions: Sequence[str] = (),
    ):
        self.interp = interp
        self.phases = list(phases)
        if len({p.label for p in self.phases}) != len(self.phases):
            raise ValueError("phase labels must be unique")
        self.phase_index = {p.label: i for i, p in enumerate(self.phases)}
        axis_names = interp.axis_names
        for p in self.phases:
            unknown = [a for a in p.free if a not in axis_names]
            if unknown:
                raise ValueError(f"phase {p.label}: free axes {unknown} not in grid axes {axis_names}")
            missing = [a for a in axis_names if a not in p.free and a not in p.fixed]
            if missing:
                raise ValueError(f"phase {p.label}: axes {missing} are neither free nor fixed")

        # -------- keys to predict
        if keys is None:
            if obs is not None:
                keys = obs.keys()
            else:
                keys = [(p.label, ion) for p in self.phases for ion in interp.species]
        self.keys: list[tuple[str, str]] = [(str(c), str(i)) for c, i in keys]
        if predict_ions:
            for c in {k[0] for k in self.keys}:
                for ion in predict_ions:
                    if (c, ion) not in self.keys:
                        self.keys.append((c, ion))
        self.components: list[str] = list(dict.fromkeys(c for c, _ in self.keys))
        if mapping is None:
            mapping = {c: [c] for c in self.components}
        self.mapping: dict[str, list[str]] = {}
        for c in self.components:
            if c not in mapping:
                raise ValueError(f"observed component {c!r} has no phase mapping; phases are {list(self.phase_index)}")
            phs = [str(p) for p in mapping[c]]
            bad = [p for p in phs if p not in self.phase_index]
            if bad:
                raise ValueError(f"mapping for {c!r} names unknown phases {bad}")
            self.mapping[c] = phs
        for ion in {i for _, i in self.keys}:
            interp.index_of(ion)  # raises KeyError for species the grid lacks

        # -------- parameter vector
        full_names: list[str] = []
        full_bounds: list[tuple[float, float]] = []
        self._phase_slots: list[dict[str, Any]] = []
        self._patterns: list[BoundPattern | None] = []
        grid_bounds = dict(zip(axis_names, [tuple(b) for b in interp.bounds]))
        for p in self.phases:
            slot: dict[str, Any] = {"axes": {}, "offsets": {}}
            for a in p.free:
                lo, hi = p.bounds.get(a, grid_bounds[a])
                glo, ghi = grid_bounds[a]
                lo, hi = max(lo, glo), min(hi, ghi)
                if not lo < hi:
                    raise ValueError(f"phase {p.label}: empty bounds for {a}: ({lo}, {hi})")
                slot["axes"][a] = len(full_names)
                full_names.append(f"{p.label}_{a}")
                full_bounds.append((lo, hi))
            for el, (lo, hi) in p.offsets.items():
                slot["offsets"][el] = len(full_names)
                full_names.append(p.offset_name(el))
                full_bounds.append((lo, hi))
            self._patterns.append(self._bind_pattern(p, slot, full_names, full_bounds))
            self._phase_slots.append(slot)
        self.full_names = tuple(full_names)
        self.full_bounds = np.array(full_bounds, dtype=float).reshape(-1, 2)

        # -------- ties: sampled name -> copied to tied names
        ties = dict(ties or {})
        for a, b in ties.items():
            if a not in full_names or b not in full_names:
                raise ValueError(f"tie {a!r} -> {b!r} names unknown parameters")
            if b in ties:
                raise ValueError("chained ties are not supported")
        self.ties = ties
        self.param_names = tuple(n for n in full_names if n not in ties)
        self._sampled_to_full = np.array([full_names.index(n) for n in self.param_names])
        self._tie_pairs = [(full_names.index(a), full_names.index(b)) for a, b in ties.items()]
        self.bounds = self.full_bounds[self._sampled_to_full]
        self.n_params = len(self.param_names)

        # -------- inequalities on full-vector parameters
        self._ineqs: list[tuple[int, str, int]] = []
        for text in inequalities:
            a, op, b = parse_inequality(text)
            if a not in full_names or b not in full_names:
                raise ValueError(f"inequality {text!r} names unknown parameters (known: {full_names})")
            self._ineqs.append((full_names.index(a), op, full_names.index(b)))

        self.max_length_kpc = max_length_kpc
        self.total_max_length_kpc = total_max_length_kpc
        self.jeans = bool(jeans)
        self._species_index = {ion: interp.index_of(ion) for ion in {i for _, i in self.keys}}
        self._need_extras = bool(max_length_kpc is not None or total_max_length_kpc is not None or jeans)
        # Gaussian log U priors: (full index of lognH, log(phi/c) at the model z, mu, sigma)
        self._logU_priors: list[tuple[int, float, float, float]] = []
        for p, slot in zip(self.phases, self._phase_slots):
            if p.logU_gaussian is not None:
                z = interp.grid.meta.get("z")
                if z is None:
                    raise ValueError(f"phase {p.label}: a logU_gaussian prior needs a z-fixed interpolator (meta z)")
                lphi = float(log_phi_over_c(interp.grid, float(z)))
                self._logU_priors.append((slot["axes"]["lognH"], lphi, *p.logU_gaussian))

    def _bind_pattern(self, p: Phase, slot: Mapping[str, Any], full_names: list[str],
                      full_bounds: list[tuple[float, float]]) -> BoundPattern | None:
        """Bind the phase's abundance pattern and append its parameters ``{label}_<name>`` after the offsets."""
        if p.abundance_pattern is None:
            return None
        bound = p.abundance_pattern.bind(p, self.interp, offset_index=dict(slot["offsets"]),
                                         first_index=len(full_names))
        names, bounds = tuple(bound.param_names), tuple(bound.param_bounds)
        if len(names) != len(bounds):
            raise ValueError(f"phase {p.label}: abundance pattern gives {len(names)} parameter names "
                             f"but {len(bounds)} bounds")
        for suffix, (lo, hi) in zip(names, bounds):
            name = f"{p.label}_{suffix}"
            if name in full_names:
                raise ValueError(f"phase {p.label}: abundance-pattern parameter {name!r} is already a parameter")
            full_names.append(name)
            full_bounds.append((lo, hi))
        return bound

    # ------------------------------------------------------------------ parameter handling
    def expand(self, theta: np.ndarray) -> np.ndarray:
        """Sampled vector(s) ``(B, n_params)`` -> full vector(s) ``(B, n_full)`` with ties applied."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        full = np.empty((theta.shape[0], len(self.full_names)), dtype=float)
        full[:, self._sampled_to_full] = theta
        for a, b in self._tie_pairs:
            full[:, a] = full[:, b]
        return full

    def phase_axes(self, full: np.ndarray, i: int) -> np.ndarray:
        """Axis coordinates ``(B, n_axes)`` of phase ``i`` in the interpolator's axis order."""
        p = self.phases[i]
        slot = self._phase_slots[i]
        B = full.shape[0]
        out = np.empty((B, len(self.interp.axis_names)), dtype=float)
        for j, a in enumerate(self.interp.axis_names):
            if a in slot["axes"]:
                out[:, j] = full[:, slot["axes"][a]]
            else:
                out[:, j] = p.fixed[a]
        return out

    def _phase_columns(self, full: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, list[dict[str, np.ndarray]]]:
        """Per-phase log N ``(B, n_species)`` with offsets applied, the inside mask, per-phase extras."""
        cols = []
        inside = np.ones(full.shape[0], dtype=bool)
        extras = []
        for i, p in enumerate(self.phases):
            X = self.phase_axes(full, i)
            vals, ok = self.interp.with_mask(X)
            inside &= ok
            slot = self._phase_slots[i]
            bound = self._patterns[i]
            if bound is not None:
                vals = bound.apply(vals, full)
            if slot["offsets"] or p.fixed_offsets:
                vals = vals.copy()
                for j, ion in enumerate(self.interp.species):
                    el = element_of(ion)
                    if el in slot["offsets"]:
                        vals[:, j] += full[:, slot["offsets"][el]]
                    elif el in p.fixed_offsets:
                        vals[:, j] += p.fixed_offsets[el]
            cols.append(vals)
            extras.append(self.interp.extras(X) if self._need_extras else {})
        return cols, inside, extras

    # ------------------------------------------------------------------ predictions
    def predict(self, theta: np.ndarray) -> np.ndarray:
        """``(B, n_params)`` -> predicted log N ``(B, n_keys)`` (NaN rows outside the grid)."""
        full = self.expand(theta)
        cols, inside, _ = self._phase_columns(full)
        return self._combine(cols, inside)

    def predict_with_mask(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        full = self.expand(theta)
        cols, inside, _ = self._phase_columns(full)
        return self._combine(cols, inside), inside

    def _combine(self, cols: list[np.ndarray], inside: np.ndarray) -> np.ndarray:
        B = cols[0].shape[0]
        out = np.empty((B, len(self.keys)), dtype=float)
        for k, (comp, ion) in enumerate(self.keys):
            j = self._species_index[ion]
            phs = self.mapping[comp]
            if len(phs) == 1:
                out[:, k] = cols[self.phase_index[phs[0]]][:, j]
            else:
                out[:, k] = log_sum10(np.stack([cols[self.phase_index[p]][:, j] for p in phs], axis=0), axis=0)
        out[~inside] = np.nan
        return out

    def predict_dict(self, theta: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
        pred = self.predict(theta)
        return {key: pred[:, k] for k, key in enumerate(self.keys)}

    # ------------------------------------------------------------------ priors
    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        """Box + inequalities + derived-quantity priors, ``(B,)`` with ``-inf`` where violated."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        lp = np.zeros(theta.shape[0], dtype=float)
        outside = np.any((theta < self.bounds[:, 0]) | (theta > self.bounds[:, 1]), axis=1)
        lp[outside] = -np.inf
        full = self.expand(theta)
        for a, op, b in self._ineqs:
            lp[~_OPS[op](full[:, a], full[:, b])] = -np.inf
        for i, p in enumerate(self.phases):
            slot = self._phase_slots[i]
            for el, (mu, sig) in p.offset_gaussian.items():
                if el in slot["offsets"]:
                    x = full[:, slot["offsets"][el]]
                    lp += -0.5 * ((x - mu) / sig) ** 2
        for j, lphi, mu, sig in self._logU_priors:
            lp += -0.5 * ((lphi - full[:, j] - mu) / sig) ** 2
        for bound in self._patterns:
            if bound is not None:
                for term in bound.log_prior_terms(full):
                    lp += term
        if self._need_extras:
            lp += self._derived_log_prior(full)
        return lp

    def _phase_length(self, full: np.ndarray, i: int, ex: Mapping[str, np.ndarray]) -> np.ndarray:
        X = self.phase_axes(full, i)
        lognH = X[:, self.interp.axis_names.index("lognH")]
        logNH = ex.get("logNH_total")
        if logNH is None:
            raise KeyError("length priors need the 'logNH_total' extra in the grid")
        return log_length_kpc(logNH, lognH)

    def _derived_log_prior(self, full: np.ndarray) -> np.ndarray:
        lp = np.zeros(full.shape[0], dtype=float)
        _, _, extras = self._phase_columns(full)
        lengths = []
        for i, p in enumerate(self.phases):
            ex = extras[i]
            logL = self._phase_length(full, i, ex)
            lengths.append(logL)
            cap = None
            if isinstance(self.max_length_kpc, Mapping):
                cap = self.max_length_kpc.get(p.label)
            elif self.max_length_kpc is not None:
                cap = float(self.max_length_kpc)
            if cap is not None:
                lp[~(logL <= np.log10(cap))] = -np.inf
            if self.jeans:
                X = self.phase_axes(full, i)
                lognH = X[:, self.interp.axis_names.index("lognH")]
                logLJ = log_jeans_length_kpc(ex["logT"], lognH)
                lp[~(logL <= logLJ)] = -np.inf
        if self.total_max_length_kpc is not None:
            total = log_sum10(np.stack(lengths, axis=0), axis=0)
            lp[~(total <= np.log10(float(self.total_max_length_kpc)))] = -np.inf
        lp[~np.isfinite(lp)] = -np.inf
        return lp

    # ------------------------------------------------------------------ derived quantities
    def derived(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """Per-phase ``{label}_logT/_logU/_logNH/_logNHI/_logL_kpc/_logM_msun/_logP_k/_[X/H]`` and totals."""
        full = self.expand(theta)
        out: dict[str, np.ndarray] = {}
        lengths, masses, columns = [], [], []
        for i, p in enumerate(self.phases):
            X = self.phase_axes(full, i)
            ex = self.interp.extras(X)
            lognH = X[:, self.interp.axis_names.index("lognH")]
            if "logZ" in self.interp.axis_names:
                logZ = X[:, self.interp.axis_names.index("logZ")]
                bound = self._patterns[i]
                pattern_out = bound.derived(full, logZ) if bound is not None else None
                if pattern_out is not None:
                    out.update(pattern_out)
                else:
                    out[f"{p.label}_[{p.reference}/H]"] = logZ
                    slot = self._phase_slots[i]
                    for el, j in slot["offsets"].items():
                        out[f"{p.label}_[{el}/H]"] = logZ + full[:, j]
                    for el, off in p.fixed_offsets.items():
                        out[f"{p.label}_[{el}/H]"] = logZ + off
            for name in ("logT", "logU", "logNHI"):
                if name in ex:
                    out[f"{p.label}_{name}"] = ex[name]
            if "logNH_total" in ex:
                logNH = ex["logNH_total"]
                out[f"{p.label}_logNH"] = logNH
                logL = log_length_kpc(logNH, lognH)
                out[f"{p.label}_logL_kpc"] = logL
                out[f"{p.label}_logM_msun"] = log_mass_msun(logNH, lognH)
                lengths.append(logL)
                masses.append(out[f"{p.label}_logM_msun"])
                columns.append(logNH)
            if "logT" in ex:
                out[f"{p.label}_logP_k"] = log_pressure_k(lognH, ex["logT"])
        if len(self.phases) > 1 and lengths:
            out["total_logNH"] = log_sum10(np.stack(columns), axis=0)
            out["total_logL_kpc"] = log_sum10(np.stack(lengths), axis=0)
            out["total_logM_msun"] = log_sum10(np.stack(masses), axis=0)
        return out

    def prior_spec(self) -> dict[str, str]:
        spec = {n: f"Uniform({lo:g}, {hi:g})" for n, (lo, hi) in zip(self.param_names, self.bounds)}
        for j, lphi, mu, sig in self._logU_priors:
            n = self.full_names[j]
            if n in spec:
                spec[n] += f" x Normal(logU = {lphi:.4f} - lognH; {mu:g}, {sig:g})"
        for bound in self._patterns:
            if bound is None:
                continue
            for n, note in bound.prior_notes().items():
                if n in spec:
                    spec[n] += note
        return spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "phases": [p.to_dict() for p in self.phases],
            "keys": [list(k) for k in self.keys],
            "mapping": {c: list(v) for c, v in self.mapping.items()},
            "ties": dict(self.ties),
            "inequalities": [f"{self.full_names[a]} {op} {self.full_names[b]}" for a, op, b in self._ineqs],
            "max_length_kpc": self.max_length_kpc if not isinstance(self.max_length_kpc, Mapping) else dict(self.max_length_kpc),
            "total_max_length_kpc": self.total_max_length_kpc,
            "jeans": self.jeans,
            "param_names": list(self.param_names),
            "bounds": self.bounds.tolist(),
            "grid_axes": list(self.interp.axis_names),
            "grid_species": list(self.interp.species),
        }
