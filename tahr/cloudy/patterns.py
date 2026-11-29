"""Abundance patterns: element-dependent shifts of a phase's columns, as a plug-in of :class:`~tahr.cloudy.model.Phase`.

A :class:`~tahr.cloudy.model.Phase` predicts ionic columns from a scaled-solar grid. After interpolation, each
ion of element X can be shifted by a free offset ``[X/ref]`` (a sampled parameter) or by a fixed offset. An
*abundance pattern* adds another shift that depends on the element. It can bring its own sampled
parameters, prior terms and derived quantities. Examples are a group of elements whose abundances move
together, a nucleosynthetic template, or a depletion sequence whose amplitude is fitted. Pass one as
``Phase(..., abundance_pattern=pattern)``.

A pattern has two parts:

* an :class:`AbundancePattern`: the configuration stored on the Phase. It should be immutable (a frozen
  dataclass works well), because a Phase is frozen and may be shared between models;
* a :class:`BoundPattern`: what ``AbundancePattern.bind`` returns when a
  :class:`~tahr.cloudy.model.CloudModel` is built. It is compiled against one phase and one interpolator
  (species order, grid solar scale), and it knows where its parameters sit in the model's parameter matrix.

Both are protocols (duck-typed). Any object with these attributes and methods works, and nothing needs to
inherit from these classes.

Where the hooks run
-------------------
These positions are part of the contract, so a given configuration always produces the same numbers in
the same order:

1. ``Phase(...)``: if ``pattern.reference`` is not None it replaces ``Phase.reference``. Then
   ``pattern.validate(phase)`` runs. This happens first in ``Phase.__post_init__``, before the phase's own
   checks and before its mappings are normalised: read ``phase.offsets`` and the other fields as
   mappings, not as dicts.
2. Free offsets are named ``pattern.offset_name(label, element)``. Return None to keep the default name
   ``"{label}_[X/{reference}]"``.
3. Parameter vector. For each phase in order: its free axes, then its free offsets, then the pattern's
   parameters ``f"{label}_{suffix}"`` for each suffix in ``BoundPattern.param_names``, with
   ``BoundPattern.param_bounds``. The pattern's columns of the full matrix are therefore ``first_index``,
   ``first_index + 1``, and so on. Ties and inequalities may name these parameters like any other.
4. ``CloudModel.predict``: the interpolated columns ``vals`` of the phase, shape ``(B, n_species)`` in
   ``interp.species`` order, go through ``BoundPattern.apply(vals, full)``. The phase's free and fixed
   offsets are added after that, and then the phases are summed. Return a new array; do not modify
   ``vals`` in place.
5. ``CloudModel.log_prior``: the box, the inequalities, the offset Gaussians and the log U Gaussians come
   first. Then, for each phase in order, every array yielded by ``BoundPattern.log_prior_terms(full)``
   (shape ``(B,)``) is added in turn. The length and Jeans priors come last.
6. ``CloudModel.derived``: when the grid has a ``logZ`` axis, a dict returned by
   ``BoundPattern.derived(full, logZ)`` takes the place of the phase's default ``{label}_[X/H]`` entries.
   Its keys are inserted at that point, in the dict's order, before the phase's ``logT``, ``logU``, ...
   entries. Return None to keep the default entries. The method is not called when the grid has no
   ``logZ`` axis.
7. ``CloudModel.prior_spec``: each ``(name, note)`` from ``BoundPattern.prior_notes()`` appends ``note``
   to the entry of the full parameter ``name``. A tied parameter has no entry, and its note is dropped.
   Start the note with ``" x "`` to follow the ``"Uniform(lo, hi) x Normal(...)"`` style.
8. ``Phase.to_dict``: the dict from ``pattern.spec_entries()`` is merged into the phase's entry, after
   its own keys, and is saved with the result. Saved results are read back as plain dicts. tahr never
   rebuilds a pattern from them, so a reader that needs the pattern must construct it again.

``full`` is always the model's full parameter matrix, shape ``(B, n_full)``, with ties already applied.
Use ``CloudModel.full_names`` to find columns by name.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

import numpy as np

__all__ = ["AbundancePattern", "BoundPattern"]


@runtime_checkable
class BoundPattern(Protocol):
    """An abundance pattern compiled against one phase of a :class:`~tahr.cloudy.model.CloudModel`.

    ``param_names`` are suffixes: the model samples them as ``f"{label}_{suffix}"`` right after the
    phase's free offsets, so they occupy the full-matrix columns ``first_index, first_index + 1, ...``
    (the ``first_index`` given to :meth:`AbundancePattern.bind`). ``param_bounds`` holds one ``(lo, hi)``
    box per name. Both may be empty for a pattern with no free parameters.
    """

    param_names: tuple[str, ...]
    param_bounds: tuple[tuple[float, float], ...]

    def apply(self, vals: np.ndarray, full: np.ndarray) -> np.ndarray:
        """Shifted log N ``(B, n_species)`` from interpolated ``vals`` (applied before the phase's offsets)."""
        ...

    def log_prior_terms(self, full: np.ndarray) -> Iterable[np.ndarray]:
        """Extra log-prior terms, each of shape ``(B,)``, added to the model's log prior in this order."""
        ...

    def derived(self, full: np.ndarray, logZ: np.ndarray) -> Mapping[str, np.ndarray] | None:
        """Ordered ``{name: (B,)}`` that replaces the phase's default ``[X/H]`` entries, or None to keep them."""
        ...

    def prior_notes(self) -> Mapping[str, str]:
        """Full parameter name -> text appended to its :meth:`~tahr.cloudy.model.CloudModel.prior_spec` entry."""
        ...


@runtime_checkable
class AbundancePattern(Protocol):
    """Per-phase abundance pattern: an element-dependent shift of a phase's interpolated columns, with
    optional sampled parameters, priors and derived quantities. Pass it as ``Phase(abundance_pattern=...)``.

    ``reference``: when not None, it replaces the phase's reference element. The reference cannot carry an
    offset, and the default derived entries are named after it.
    """

    reference: str | None

    def validate(self, phase: Any) -> None:
        """Raise ValueError if ``phase`` is inconsistent with this pattern (called while the Phase is built)."""
        ...

    def offset_name(self, label: str, element: str) -> str | None:
        """Name of the phase's free offset on ``element``, or None for the default ``"{label}_[X/ref]"``."""
        ...

    def spec_entries(self) -> Mapping[str, Any]:
        """JSON-serialisable entries merged into ``Phase.to_dict()`` (and so saved with a result)."""
        ...

    def bind(self, phase: Any, interp: Any, *, offset_index: Mapping[str, int], first_index: int) -> BoundPattern:
        """Compile against ``phase`` and the model's interpolator.

        ``offset_index`` maps each element with a free offset in the phase to its column in the full
        parameter matrix. ``first_index`` is the column of the pattern's first parameter.
        """
        ...
