"""Fitting-mask windows.

Replaces the legacy ``mask_dict`` schema with a typed, plain-float container. All
velocity values are Python floats (km/s); the legacy dict form (with astropy Quantity
velocities) is accepted in :meth:`LineWindowSet.from_mask_dict` for back-compat.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping, Sequence

import numpy as np
from astropy import units as u

from ._constants import C_KMS
from ._units import _strip_units
from .atomic import CATALOG, LineCatalog

__all__ = ["Exclude", "LineWindow", "LineWindowSet"]


class Exclude:
    """Velocity sub-ranges (km/s) to *remove* from a line's default symmetric window.

    Passed as an :meth:`LineWindowSet.per_line` override value. ``Exclude((60., 200.))``
    keeps the default ``(-default_half, +default_half)`` window but subtracts the
    60–200 km/s sub-range — the natural way to mask a contaminant sitting inside an
    otherwise-good window, or to skip a saturated line core — yielding the complementary
    disjoint ranges. Multiple sub-ranges may be given:
    ``Exclude((-50., 0.), (60., 200.))``.

    A dedicated type (rather than a bare tuple) is required because a raw tuple of
    ``(lo, hi)`` pairs already means "use these as the explicit velocity ranges".
    """

    __slots__ = ("subranges",)

    def __init__(self, *subranges):
        self.subranges = tuple((float(lo), float(hi)) for (lo, hi) in subranges)

    def __repr__(self) -> str:
        return f"Exclude{self.subranges}"

    def __eq__(self, other) -> bool:
        return isinstance(other, Exclude) and self.subranges == other.subranges

    def __hash__(self) -> int:
        return hash((Exclude, self.subranges))


def _subtract_ranges(
    base: tuple[float, float], excludes: Sequence[tuple[float, float]]
) -> tuple[tuple[float, float], ...]:
    """Subtract each ``(lo, hi)`` in ``excludes`` from the ``base`` interval.

    Returns the surviving disjoint, sorted intervals (possibly empty if the excludes
    cover ``base`` entirely). Excludes that overlap or extend past ``base`` are handled.
    """
    intervals = [(float(base[0]), float(base[1]))]
    for ex in excludes:
        a, b = float(ex[0]), float(ex[1])
        if a > b:
            a, b = b, a
        new: list[tuple[float, float]] = []
        for lo, hi in intervals:
            if b <= lo or a >= hi:  # no overlap
                new.append((lo, hi))
                continue
            if lo < a:
                new.append((lo, a))
            if b < hi:
                new.append((b, hi))
        intervals = new
    return tuple(intervals)


def _resolve_window_spec(spec, default_half_kms: float) -> tuple:
    """Resolve a per-line window override into a tuple of ``(lo, hi)`` km/s ranges.

    * ``None``                         -> single symmetric ``(-default_half, +default_half)``
    * ``float`` / ``int`` ``v_half``   -> single symmetric ``(-v_half, +v_half)``
    * :class:`Exclude`                 -> the symmetric default minus the listed sub-ranges
    * sequence of ``(lo, hi)`` pairs   -> those explicit (possibly disjoint) ranges
    """
    half = float(_strip_units(default_half_kms, u.km / u.s))
    if spec is None:
        return ((-half, half),)
    if isinstance(spec, Exclude):
        return _subtract_ranges((-half, half), spec.subranges)
    if isinstance(spec, (int, float)):
        v = float(spec)
        return ((-v, v),)
    return tuple(
        (_strip_units(lo, u.km / u.s), _strip_units(hi, u.km / u.s)) for lo, hi in spec
    )


@dataclass(frozen=True)
class LineWindow:
    """A set of velocity intervals for one (tempname, z) pair.

    The intervals are union'd when computing pixel masks. ``label`` is an optional
    free-text tag the user may set for grouping windows in plots or summary tables.
    """

    tempname: str
    z: float
    velocity_ranges_kms: tuple
    label: str | None = None


@dataclass(frozen=True)
class LineWindowSet:
    """A container of :class:`LineWindow` objects with mask-building helpers.

    All operations on the set are construction-time numpy; no JAX. Masks returned by
    :meth:`to_pixel_mask` and :meth:`complement_mask` are plain numpy boolean arrays
    suitable as static weight selectors in a fit loss.
    """

    windows: tuple = field(default=())
    catalog: LineCatalog = field(default_factory=lambda: CATALOG)

    def __post_init__(self) -> None:
        # Store canonical line names, so that windows match absorbers and per-line settings
        # by name whatever alias the caller used. Unknown names are left for the lookup at
        # mask time to report.
        wins = []
        for w in self.windows:
            name = self.catalog.canonical(w.tempname, strict=False)
            wins.append(w if name == w.tempname else replace(w, tempname=name))
        object.__setattr__(self, "windows", tuple(wins))

    @classmethod
    def from_mask_dict(cls, mask_dict: Mapping, catalog: LineCatalog = CATALOG) -> "LineWindowSet":
        """Convert the legacy ``mask_dict`` schema.

        Expected shape::

            {'redshifts': [
                {'label': 'Main', 'z': 0.5717,
                 'lines': ['HI_1215', 'HI_1025', ...],
                 'vrange': {'HI_1215': [(-500*u.km/u.s, 500*u.km/u.s)], ...}},
                ...
            ]}

        Velocity tuples may be astropy Quantities (legacy) or plain floats (new). Line names
        in ``lines`` and in the ``vrange`` keys may be canonical names or aliases; an unknown
        name raises ``KeyError``. A line with no ``vrange`` entry gets ``(-500, 500)`` km/s.
        """
        windows: list[LineWindow] = []
        if "redshifts" not in mask_dict:
            raise ValueError("mask_dict must have a 'redshifts' key")
        for entry in mask_dict["redshifts"]:
            z = float(entry["z"])
            label = entry.get("label")
            lines = [catalog.canonical(t) for t in entry.get("lines", [])]
            vrange_map = catalog.canonical_keys(entry.get("vrange", {}), "mask_dict vrange")
            for tempname in lines:
                ranges = vrange_map.get(tempname, [(-500.0, 500.0)])
                # Normalize ranges to tuple of (lo, hi) plain floats
                normalized = tuple(
                    (_strip_units(lo, u.km / u.s), _strip_units(hi, u.km / u.s))
                    for lo, hi in ranges
                )
                windows.append(
                    LineWindow(
                        tempname=tempname,
                        z=z,
                        velocity_ranges_kms=normalized,
                        label=label,
                    )
                )
        return cls(windows=tuple(windows), catalog=catalog)

    @classmethod
    def uniform(
        cls,
        *,
        tempnames: Sequence[str],
        z: float,
        vmin: float,
        vmax: float,
        label: str | None = None,
        catalog: LineCatalog = CATALOG,
    ) -> "LineWindowSet":
        """Convenience: same ``(vmin, vmax)`` for every ``(tempname, z)`` pair."""
        vmin_f = _strip_units(vmin, u.km / u.s)
        vmax_f = _strip_units(vmax, u.km / u.s)
        ranges = ((vmin_f, vmax_f),)
        windows = tuple(
            LineWindow(tempname=t, z=z, velocity_ranges_kms=ranges, label=label)
            for t in tempnames
        )
        return cls(windows=windows, catalog=catalog)

    @classmethod
    def per_line(
        cls,
        *,
        tempnames: Sequence[str],
        z: float,
        default_half_kms: float,
        overrides: Mapping[str, object] | None = None,
        label: str | None = None,
        catalog: LineCatalog = CATALOG,
    ) -> "LineWindowSet":
        """Build one :class:`LineWindow` per tempname with optional per-line overrides.

        Every line gets a symmetric ``(-default_half_kms, +default_half_kms)`` window
        unless ``overrides[tempname]`` says otherwise. Each override value is resolved
        by :func:`_resolve_window_spec`:

        * ``float`` ``v_half``           -> a single symmetric ``±v_half`` km/s window
        * sequence of ``(lo, hi)`` pairs -> those explicit (possibly disjoint) ranges
        * :class:`Exclude`               -> the symmetric default minus the sub-ranges
          (mask a contaminant / skip a line core)

        This generalizes the hand-written per-line window logic that callers otherwise
        re-implement for each fit. Combine sets from different ``default_half_kms`` (e.g.
        a UV group and an optical group) with :meth:`merge` or ``+``.
        """
        overrides = catalog.canonical_keys(overrides or {}, "per_line overrides")
        names = [catalog.canonical(t) for t in tempnames]
        windows = tuple(
            LineWindow(
                tempname=t,
                z=z,
                velocity_ranges_kms=_resolve_window_spec(overrides.get(t), default_half_kms),
                label=label,
            )
            for t in names
        )
        return cls(windows=windows, catalog=catalog)

    @classmethod
    def merge(cls, *sets: "LineWindowSet") -> "LineWindowSet":
        """Concatenate several :class:`LineWindowSet` objects into one.

        The catalog of the first set is kept. Equivalent to chaining ``+``.
        """
        if not sets:
            return cls()
        windows: tuple = ()
        for s in sets:
            windows = windows + tuple(s.windows)
        return cls(windows=windows, catalog=sets[0].catalog)

    def __add__(self, other: "LineWindowSet") -> "LineWindowSet":
        if not isinstance(other, LineWindowSet):
            return NotImplemented
        return LineWindowSet(windows=self.windows + other.windows, catalog=self.catalog)

    # --- mutation-by-replacement helpers ---

    def add(self, window: LineWindow) -> "LineWindowSet":
        return LineWindowSet(windows=self.windows + (window,), catalog=self.catalog)

    def add_window(
        self,
        tempname: str,
        z: float,
        velocity_ranges_kms: Sequence[tuple],
        label: str | None = None,
    ) -> "LineWindowSet":
        """Append a :class:`LineWindow`. Velocity values may be Quantities or floats."""
        normalized = tuple(
            (_strip_units(lo, u.km / u.s), _strip_units(hi, u.km / u.s))
            for (lo, hi) in velocity_ranges_kms
        )
        return self.add(LineWindow(tempname, z, normalized, label))

    # --- mask-building ---

    def _observed_centers(self) -> list[tuple[LineWindow, float]]:
        out: list[tuple[LineWindow, float]] = []
        for w in self.windows:
            lam0 = self.catalog.lookup(w.tempname).lam0_aa
            out.append((w, lam0 * (1.0 + w.z)))
        return out

    def to_pixel_mask(self, wave_aa: np.ndarray) -> np.ndarray:
        """Return a boolean (n_wave,) mask: True inside any window of any line."""
        wave_aa = np.asarray(wave_aa)
        mask = np.zeros(wave_aa.shape, dtype=bool)
        for w, lam_obs in self._observed_centers():
            for v_lo, v_hi in w.velocity_ranges_kms:
                lo = lam_obs * (1.0 + v_lo / C_KMS)
                hi = lam_obs * (1.0 + v_hi / C_KMS)
                mask |= (wave_aa >= lo) & (wave_aa <= hi)
        return mask

    def complement_mask(
        self,
        wave_aa: np.ndarray,
        within_window_vrange_kms: tuple[float, float] = (-1000.0, 1000.0),
    ) -> np.ndarray:
        """Pixels within ±``within_window_vrange_kms`` of any line but outside the
        actual fit windows. Useful for plotting "masked" regions of context."""
        wave_aa = np.asarray(wave_aa)
        v_lo, v_hi = within_window_vrange_kms
        coverage = np.zeros(wave_aa.shape, dtype=bool)
        for _, lam_obs in self._observed_centers():
            lo = lam_obs * (1.0 + v_lo / C_KMS)
            hi = lam_obs * (1.0 + v_hi / C_KMS)
            coverage |= (wave_aa >= lo) & (wave_aa <= hi)
        return coverage & ~self.to_pixel_mask(wave_aa)

    def continuum_node_veto_aa(self) -> list[tuple[float, float]]:
        """Return a flat list of merged, non-overlapping observed-frame intervals
        forbidden to continuum knots (the union of all windows' λ ranges).
        """
        intervals: list[tuple[float, float]] = []
        for w, lam_obs in self._observed_centers():
            for v_lo, v_hi in w.velocity_ranges_kms:
                lo = lam_obs * (1.0 + v_lo / C_KMS)
                hi = lam_obs * (1.0 + v_hi / C_KMS)
                intervals.append((lo, hi))
        if not intervals:
            return []
        intervals.sort()
        merged = [intervals[0]]
        for lo, hi in intervals[1:]:
            last_lo, last_hi = merged[-1]
            if lo <= last_hi:
                merged[-1] = (last_lo, max(last_hi, hi))
            else:
                merged.append((lo, hi))
        return merged

    def __len__(self) -> int:
        return len(self.windows)

    def __iter__(self) -> Iterable[LineWindow]:
        return iter(self.windows)
