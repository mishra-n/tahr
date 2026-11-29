"""Multilinear interpolation of an :class:`IonGrid` in log space, with hard bounds.

:class:`MultilinearInterpolator` is a small NumPy kernel (searchsorted per axis plus the
2^d corner weights, corner offsets precomputed once) that evaluates every species for a
batch of points in one call; it reproduces ``scipy.interpolate.RegularGridInterpolator``
(``method="linear"``) inside the grid and, unlike the predecessor code's interpolator
(``fill_value=None``), never extrapolates: points outside the box come back as NaN with
``inside=False`` so the likelihood turns them into ``-inf``. A NaN corner (a cell that was
never computed) poisons the cells around it, which is the conservative choice.

:func:`leave_one_out_error` measures how well linear interpolation between the neighbours
of a node reproduces the node itself, i.e. the error a grid twice as coarse would make.
It is what decides the axis spacing of production grids.
"""

from __future__ import annotations

import itertools
from typing import Iterable, Mapping, Sequence

import numpy as np

from .grid import IonGrid

__all__ = ["MultilinearInterpolator", "GridInterpolator", "leave_one_out_error"]


class MultilinearInterpolator:
    """Vectorised d-dimensional multilinear interpolation on a rectangular grid.

    ``axes`` are strictly increasing 1-D arrays (non-uniform spacing allowed; a length-1
    axis is treated as constant), ``values`` has shape ``(*grid_shape, k)``.
    """

    def __init__(self, axes: Sequence[np.ndarray], values: np.ndarray):
        self.axes = [np.asarray(a, dtype=float).ravel() for a in axes]
        values = np.asarray(values, dtype=float)
        shape = tuple(a.size for a in self.axes)
        if values.shape[:-1] != shape:
            raise ValueError(f"values shape {values.shape} does not match axes {shape} + (k,)")
        for i, a in enumerate(self.axes):
            if a.size > 1 and not np.all(np.diff(a) > 0):
                raise ValueError(f"axis {i} must be strictly increasing")
        self.shape = shape
        self.k = values.shape[-1]
        self.ndim = len(self.axes)
        self._flat = np.ascontiguousarray(values.reshape(-1, self.k))
        strides = np.ones(self.ndim, dtype=np.int64)
        for i in range(self.ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        # a degenerate axis contributes no offset (its "upper" corner duplicates the lower one)
        eff = strides * np.array([1 if n > 1 else 0 for n in shape], dtype=np.int64)
        self._strides = strides
        self._corner_bits = np.array(list(itertools.product((0, 1), repeat=self.ndim)), dtype=bool)
        self._corner_offsets = self._corner_bits.astype(np.int64) @ eff
        self.lo = np.array([a[0] for a in self.axes])
        self.hi = np.array([a[-1] for a in self.axes])

    def locate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lower cell indices, fractional positions and the inside mask for points ``X`` (B, d)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.ndim:
            raise ValueError(f"points have {X.shape[1]} coordinates, grid has {self.ndim} axes")
        B = X.shape[0]
        inside = np.all((X >= self.lo) & (X <= self.hi), axis=1)
        idx = np.zeros((B, self.ndim), dtype=np.int64)
        w = np.zeros((B, self.ndim), dtype=float)
        for i, a in enumerate(self.axes):
            if a.size == 1:
                continue
            j = np.searchsorted(a, X[:, i], side="right") - 1
            j = np.clip(j, 0, a.size - 2)
            idx[:, i] = j
            w[:, i] = (X[:, i] - a[j]) / (a[j + 1] - a[j])
        return idx, w, inside

    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interpolated values ``(B, k)`` (NaN outside the box) and the ``inside`` mask ``(B,)``."""
        idx, w, inside = self.locate(X)
        base = idx @ self._strides
        out = np.zeros((idx.shape[0], self.k), dtype=float)
        one_minus = 1.0 - w
        for bits, off in zip(self._corner_bits, self._corner_offsets):
            wt = np.prod(np.where(bits[None, :], w, one_minus), axis=1)
            out += wt[:, None] * self._flat[base + off]
        out[~inside] = np.nan
        return out, inside


class GridInterpolator:
    """Evaluate an :class:`IonGrid` (and its extras) at arbitrary points.

    ``fixed`` removes axes before interpolation (``{"z": 0.1}`` uses
    :meth:`IonGrid.select_z`, others :meth:`IonGrid.slice`), so a per-system interpolator
    works in 3-D with 8 corners. ``species`` restricts the output to the ions a likelihood
    needs. ``__call__`` maps ``theta (B, n_axes)`` in :attr:`axis_names` order to
    ``log N (B, n_species)``.
    """

    def __init__(
        self,
        grid: IonGrid,
        species: Iterable[str] | None = None,
        *,
        fixed: Mapping[str, float] | None = None,
        extras: Sequence[str] = ("logT", "logU", "logNH_total", "logNHI"),
    ):
        fixed = dict(fixed or {})
        if "z" in fixed:
            grid = grid.select_z(float(fixed.pop("z")))
        if fixed:
            grid = grid.slice(**fixed)
        self.grid = grid
        self.species = tuple(species) if species is not None else grid.species
        idx = [grid.index_of(s) for s in self.species]
        self.axis_names = grid.axis_names
        self.bounds = np.array([[a[0], a[-1]] for a in grid.axes.values()], dtype=float)
        axes = list(grid.axes.values())
        self._interp = MultilinearInterpolator(axes, grid.logN[..., idx])
        self.extra_names = tuple(e for e in extras if e in grid.extras)
        self._extra_interp = (
            MultilinearInterpolator(axes, np.stack([grid.extras[e].astype(float) for e in self.extra_names], axis=-1))
            if self.extra_names
            else None
        )

    @property
    def n_axes(self) -> int:
        return len(self.axis_names)

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        return self._interp(theta)[0]

    def with_mask(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._interp(theta)

    def in_bounds(self, theta: np.ndarray) -> np.ndarray:
        return self._interp.locate(theta)[2]

    def extras(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        if self._extra_interp is None:
            return {}
        vals, _ = self._extra_interp(theta)
        return {name: vals[:, i] for i, name in enumerate(self.extra_names)}

    def index_of(self, ion: str) -> int:
        try:
            return self.species.index(ion)
        except ValueError:
            raise KeyError(f"{ion!r} not among interpolated species {self.species}") from None

    def evaluate(self, **coords: float) -> dict[str, float]:
        """Single-point convenience: ``evaluate(logZ=-1, lognH=-3, logNHI=15) -> {ion: log N}``."""
        missing = [n for n in self.axis_names if n not in coords]
        if missing:
            raise KeyError(f"missing coordinates {missing}; axes are {self.axis_names}")
        theta = np.array([[float(coords[n]) for n in self.axis_names]])
        vals = self(theta)[0]
        return {s: float(v) for s, v in zip(self.species, vals)}


def leave_one_out_error(
    grid: IonGrid,
    axis: str,
    species: Iterable[str] | None = None,
    *,
    min_logN: float = 8.0,
    interior_only: bool = True,
):
    """Per-species statistics of |interp(neighbours) - node| along one axis.

    For every interior node ``j`` the value is predicted from nodes ``j-1`` and ``j+1``
    (linear in log space, exactly what the interpolator does on a grid with the node
    removed). Cells where any of the three values is below ``min_logN`` (unobservable
    columns, incl. the -30 floor) or non-finite are ignored. Returns a ``pandas.DataFrame``
    with columns ``species, n, median, p90, p95, max`` plus ``worst_<axis>`` columns giving
    the coordinates of the worst cell.
    """
    import pandas as pd

    if axis not in grid.axes:
        raise KeyError(f"grid has no axis {axis!r}; axes: {grid.axis_names}")
    species = tuple(species) if species is not None else grid.species
    i_axis = grid.axis_names.index(axis)
    x = grid.axes[axis]
    n = x.size
    if n < 3:
        raise ValueError(f"axis {axis!r} needs at least 3 nodes for a leave-one-out test")
    rows = []
    for ion in species:
        v = np.moveaxis(grid.column(ion), i_axis, 0)  # (n, ...)
        lo, mid, hi = v[:-2], v[1:-1], v[2:]
        w = ((x[1:-1] - x[:-2]) / (x[2:] - x[:-2])).reshape((-1,) + (1,) * (v.ndim - 1))
        pred = (1.0 - w) * lo + w * hi
        err = np.abs(pred - mid)
        valid = np.isfinite(err) & (lo >= min_logN) & (mid >= min_logN) & (hi >= min_logN)
        if not interior_only:
            valid = np.isfinite(err)
        e = err[valid]
        row = {"species": ion, "n": int(e.size)}
        if e.size:
            row.update(median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                       p95=float(np.percentile(e, 95)), max=float(e.max()))
            flat = np.where(valid, err, -np.inf).reshape(-1)
            k = int(np.argmax(flat))
            multi = np.unravel_index(k, err.shape)
            coords = {}
            for name, j in zip([axis] + [a for a in grid.axis_names if a != axis], multi):
                ax_vals = grid.axes[name]
                coords[f"worst_{name}"] = float(ax_vals[j + 1] if name == axis else ax_vals[j])
            row.update(coords)
        else:
            row.update(median=np.nan, p90=np.nan, p95=np.nan, max=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
