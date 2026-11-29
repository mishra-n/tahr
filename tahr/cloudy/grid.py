"""The :class:`IonGrid` container: log column densities on a rectangular parameter grid.

``logN`` has one trailing species dimension, ``extras`` hold per-cell scalars (the PIE
temperature, the ionization parameter, the total hydrogen column, run status), and
``meta`` records everything needed to reproduce the grid (the :class:`GridSpec`, the Cloudy
version, the SHA-256 of the UVB table, the solar abundance table parsed from the runs).

Everything is log10 except the ``z`` axis. Cells that were never computed are NaN;
species that Cloudy trimmed to zero are floored at ``floor_log`` (default -30) so they stay
interpolable and simply read as "no column". Nothing is ever logged twice: an ``extras`` entry
whose name starts with ``log`` is already a logarithm.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .abundances import SolarAbundances, log_ion_fraction
from .species import element_of, parse_ion
from .spec import AXIS_ORDER

__all__ = ["IonGrid", "LEGACY_AXIS_COLUMNS"]

#: Column name in a plain-text ``full_grid.dat`` table -> tahr axis name.
LEGACY_AXIS_COLUMNS: Mapping[str, str] = {
    "z": "z", "Z": "logZ", "n_H": "lognH", "NH": "logNH", "NHI": "logNHI", "T": "logT",
}

_SCHEMA = 1


def _sorted_axis(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"axis {name!r} is empty")
    if arr.size > 1 and not np.all(np.diff(arr) > 0):
        raise ValueError(f"axis {name!r} must be strictly increasing")
    return arr


@dataclass
class IonGrid:
    axes: dict[str, np.ndarray]
    species: tuple[str, ...]
    logN: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ validation
    def __post_init__(self) -> None:
        axes = {}
        for name, values in self.axes.items():
            if name not in AXIS_ORDER:
                raise ValueError(f"unknown axis {name!r}; known: {AXIS_ORDER}")
            axes[name] = _sorted_axis(values, name)
        order = [n for n in AXIS_ORDER if n in axes]
        if list(axes) != order:
            axes = {n: axes[n] for n in order}
        self.axes = axes
        self.species = tuple(str(s) for s in self.species)
        for s in self.species:
            parse_ion(s)
        if len(set(self.species)) != len(self.species):
            raise ValueError("duplicate species in IonGrid")
        self.logN = np.asarray(self.logN, dtype=float)
        expected = self.shape + (len(self.species),)
        if self.logN.shape != expected:
            raise ValueError(f"logN has shape {self.logN.shape}, expected {expected}")
        extras = {}
        for name, arr in self.extras.items():
            arr = np.asarray(arr)
            if arr.shape != self.shape:
                raise ValueError(f"extra {name!r} has shape {arr.shape}, expected {self.shape}")
            extras[str(name)] = arr
        self.extras = extras
        self.meta = dict(self.meta)

    # ------------------------------------------------------------------ basic access
    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(v) for v in self.axes.values())

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def stop_axis(self) -> str | None:
        for name in ("logNHI", "logNH"):
            if name in self.axes:
                return name
        return None

    def has(self, ion: str) -> bool:
        return ion in self.species

    def index_of(self, ion: str) -> int:
        try:
            return self.species.index(ion)
        except ValueError:
            raise KeyError(f"species {ion!r} not in grid; available: {self.species}") from None

    def column(self, ion: str) -> np.ndarray:
        """``log N(ion)`` on the full grid."""
        return self.logN[..., self.index_of(ion)]

    def extra(self, name: str) -> np.ndarray:
        try:
            return self.extras[name]
        except KeyError:
            raise KeyError(f"extra {name!r} not in grid; available: {tuple(self.extras)}") from None

    def bounds(self) -> dict[str, tuple[float, float]]:
        return {n: (float(v[0]), float(v[-1])) for n, v in self.axes.items()}

    @property
    def finite_mask(self) -> np.ndarray:
        """True where every species is finite (the cell was computed)."""
        return np.all(np.isfinite(self.logN), axis=-1)

    def solar(self) -> SolarAbundances:
        """The abundance table recorded in ``meta`` (Cloudy's default when absent)."""
        tab = self.meta.get("solar")
        if tab:
            return SolarAbundances.from_dict(tab)
        return SolarAbundances.cloudy_default()

    def ion_fraction(self, ion: str, *, solar: SolarAbundances | None = None) -> np.ndarray:
        """``log f_ion = log N_ion - log N(element)`` on the grid (needs ``logNH_total`` and a logZ axis)."""
        if "logNH_total" not in self.extras:
            raise KeyError("ion_fraction needs the 'logNH_total' extra")
        solar = solar or self.solar()
        if "logZ" in self.axes:
            logZ = self._broadcast_axis("logZ")
        else:
            sliced = [s for s in self.meta.get("sliced", []) if s.get("axis") == "logZ"]
            if not sliced:
                raise KeyError("ion_fraction needs a logZ axis or a grid sliced at a known logZ")
            logZ = float(sliced[-1]["value"])
        return log_ion_fraction(self.column(ion), self.extras["logNH_total"], logZ, element_of(ion), solar)

    def _broadcast_axis(self, name: str) -> np.ndarray:
        if name not in self.axes:
            raise KeyError(f"grid has no {name!r} axis")
        i = self.axis_names.index(name)
        shape = [1] * self.ndim
        shape[i] = len(self.axes[name])
        return np.broadcast_to(self.axes[name].reshape(shape), self.shape)

    # ------------------------------------------------------------------ transforms
    def subset(self, species: Iterable[str]) -> "IonGrid":
        species = tuple(species)
        idx = [self.index_of(s) for s in species]
        return IonGrid(dict(self.axes), species, self.logN[..., idx], dict(self.extras), dict(self.meta))

    def slice(self, **fixed: float) -> "IonGrid":
        """Remove axes by fixing them: exact node values are taken as is, interior values are
        linearly interpolated (log space), values outside the axis raise ``ValueError``.

        Every removal is recorded in ``meta["sliced"]`` so a grid never silently loses an axis.
        """
        grid = self
        for name, value in fixed.items():
            grid = grid._slice_one(name, float(value))
        return grid

    def _slice_one(self, name: str, value: float) -> "IonGrid":
        if name not in self.axes:
            raise KeyError(f"grid has no {name!r} axis (axes: {self.axis_names})")
        ax = self.axes[name]
        i_axis = self.axis_names.index(name)
        exact = np.flatnonzero(np.isclose(ax, value, rtol=0, atol=1e-9))
        if exact.size:
            i = int(exact[0])
            take = lambda arr: np.take(arr, i, axis=i_axis)  # noqa: E731
            method = "exact"
        elif ax[0] <= value <= ax[-1]:
            hi = int(np.searchsorted(ax, value))
            lo = hi - 1
            w = (value - ax[lo]) / (ax[hi] - ax[lo])

            def take(arr, lo=lo, hi=hi, w=w):
                a = np.take(arr, lo, axis=i_axis)
                b = np.take(arr, hi, axis=i_axis)
                if a.dtype.kind in "biu":
                    return np.where(w < 0.5, a, b)
                return (1.0 - w) * a + w * b

            method = "linear"
        else:
            raise ValueError(
                f"{name}={value} is outside the grid axis [{ax[0]}, {ax[-1]}]; no extrapolation"
            )
        axes = {n: v for n, v in self.axes.items() if n != name}
        extras = {k: take(v) for k, v in self.extras.items()}
        meta = dict(self.meta)
        meta["sliced"] = list(meta.get("sliced", [])) + [
            {"axis": name, "value": float(value), "method": method}
        ]
        return IonGrid(axes, self.species, take(self.logN), extras, meta)

    def select_z(self, z: float, *, tol: float = 0.005) -> "IonGrid":
        """Fix the redshift: interpolate inside the ``z`` axis, or accept a single-redshift
        grid within ``tol`` of ``z``. Raises otherwise: dropping a length-1 z axis without checking
        it against the system's redshift would mis-scale n_H."""
        if "z" not in self.axes:
            zg = self.meta.get("z")
            if zg is not None and abs(float(zg) - z) <= tol:
                return self
            raise ValueError(f"grid has no z axis and meta z={zg!r} is not within {tol} of {z}")
        ax = self.axes["z"]
        if ax.size == 1:
            if abs(ax[0] - z) <= tol:
                out = self._slice_one("z", float(ax[0]))
                out.meta["z"] = float(z)
                return out
            raise ValueError(f"single-redshift grid at z={ax[0]} is not within {tol} of z={z}")
        if not ax[0] - tol <= z <= ax[-1] + tol:
            raise ValueError(f"z={z} is outside the grid z axis [{ax[0]}, {ax[-1]}]")
        zc = float(np.clip(z, ax[0], ax[-1]))
        out = self._slice_one("z", zc)
        out.meta["z"] = float(z)
        return out

    # ------------------------------------------------------------------ IO
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema": np.array(_SCHEMA),
            "axis_names": np.array(self.axis_names),
            "species": np.array(self.species),
            "logN": self.logN,
            "extra_names": np.array(list(self.extras)),
            "meta_json": np.array(json.dumps(self.meta, default=_json_default)),
        }
        for name, values in self.axes.items():
            payload[f"axis_{name}"] = values
        for name, arr in self.extras.items():
            payload[f"extra_{name}"] = arr
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "IonGrid":
        with np.load(path, allow_pickle=False) as data:
            axis_names = [str(n) for n in data["axis_names"]]
            axes = {n: data[f"axis_{n}"] for n in axis_names}
            species = tuple(str(s) for s in data["species"])
            extras = {str(n): data[f"extra_{n}"] for n in data["extra_names"]}
            meta = json.loads(str(data["meta_json"]))
            logN = data["logN"]
        return cls(axes, species, logN, extras, meta)

    @classmethod
    def from_legacy_dat(
        cls,
        path: str | Path,
        *,
        floor_log: float = -30.0,
        axis_columns: Mapping[str, str] | None = None,
    ) -> "IonGrid":
        """Load a grid from the plain-text ``full_grid.dat`` format (whitespace table, linear ion columns).

        Column mapping: ``z Z n_H NH|NHI [T]`` are axes, ``N_<ion>`` are species (linear
        cm^-2), ``N_H_total`` -> ``logNH_total``, ``T_cloudy`` (K) -> ``logT``, and any
        ``log_*`` column is copied without re-logging. Zero columns are floored at ``floor_log``.
        """
        import pandas as pd

        table = pd.read_csv(path, sep=r"\s+")
        colmap = dict(LEGACY_AXIS_COLUMNS)
        if axis_columns:
            colmap.update(axis_columns)
        axis_cols = [c for c in table.columns if c in colmap]
        axis_names = [colmap[c] for c in axis_cols]
        order = sorted(range(len(axis_names)), key=lambda i: AXIS_ORDER.index(axis_names[i]))
        axis_cols = [axis_cols[i] for i in order]
        axis_names = [axis_names[i] for i in order]
        axes = {n: np.unique(np.asarray(table[c], dtype=float)) for n, c in zip(axis_names, axis_cols)}
        shape = tuple(len(v) for v in axes.values())
        if int(np.prod(shape)) != len(table):
            raise ValueError(
                f"{path}: {len(table)} rows do not fill a rectangular {dict(zip(axis_names, shape))} grid"
            )
        idx = [np.searchsorted(axes[n], np.asarray(table[c], dtype=float)) for n, c in zip(axis_names, axis_cols)]
        flat = np.ravel_multi_index(idx, shape)
        if len(np.unique(flat)) != len(table):
            raise ValueError(f"{path}: duplicate grid points")

        def cube(values: np.ndarray, fill: float = np.nan) -> np.ndarray:
            out = np.full(shape, fill, dtype=float).ravel()
            out[flat] = values
            return out.reshape(shape)

        species_cols = [c for c in table.columns if c.startswith("N_") and c != "N_H_total"]
        species = tuple(c[2:] for c in species_cols)
        logN = np.empty(shape + (len(species),), dtype=float)
        for k, c in enumerate(species_cols):
            logN[..., k] = cube(_log_floor(np.asarray(table[c], dtype=float), floor_log))
        extras: dict[str, np.ndarray] = {}
        if "N_H_total" in table.columns:
            extras["logNH_total"] = cube(_log_floor(np.asarray(table["N_H_total"], dtype=float), floor_log))
        if "T_cloudy" in table.columns:
            extras["logT"] = cube(_log_floor(np.asarray(table["T_cloudy"], dtype=float), np.nan))
        for c in table.columns:
            if c.startswith("log_"):
                extras[c] = cube(np.asarray(table[c], dtype=float))
        if "logNHI" in axes:
            extras.setdefault("logNHI", cube(np.asarray(table[axis_cols[axis_names.index("logNHI")]], dtype=float)))
        meta = {
            "source": str(Path(path).resolve()),
            "legacy": True,
            "floor_log": floor_log,
            "solar": SolarAbundances.cloudy_default().to_dict(),
        }
        if len(axes.get("z", [])) == 1:
            meta["z"] = float(axes["z"][0])
        return cls(axes, species, logN, extras, meta)

    # ------------------------------------------------------------------ reporting
    def describe(self) -> str:
        lines = [f"IonGrid: {self.n_species} species on {dict(zip(self.axis_names, self.shape))}"]
        for name, ax in self.axes.items():
            step = np.diff(ax)
            step_txt = f"step {step.min():.4g}" if step.size and np.allclose(step, step[0]) else "non-uniform"
            lines.append(f"  {name:8s} {ax[0]:>8.4g} .. {ax[-1]:<8.4g} n={ax.size:<4d} {step_txt}")
        n_bad = int((~self.finite_mask).sum())
        lines.append(f"  cells: {int(np.prod(self.shape))}, not computed: {n_bad}")
        lines.append(f"  extras: {', '.join(self.extras) or '-'}")
        lines.append(f"  species: {', '.join(self.species)}")
        if self.meta.get("sliced"):
            lines.append(f"  sliced: {self.meta['sliced']}")
        return "\n".join(lines)


def _log_floor(values: np.ndarray, floor: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    pos = values > 0
    out[pos] = np.log10(values[pos])
    zero = values == 0
    out[zero] = floor
    return out


def _json_default(obj: Any):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"not JSON serialisable: {type(obj)}")
