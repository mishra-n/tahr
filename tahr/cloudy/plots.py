"""Figures for Cloudy grids and photoionization posteriors.

Grid-exploration views and posterior plots:

* grid views -- :func:`plot_grid_map` (2-D map of a species with ion contours at the
  observed values, cloud-size contours and an optional hatched "too large" region),
  :func:`plot_grid_map_panels` (a matrix of such maps over a third axis and abundance
  offsets), :func:`plot_ion_curves` (log N or ion fraction along one axis with the
  observations as bands/arrows), :func:`plot_fion_vs_T`, :func:`plot_ratio_map`
  (ratio of two ions with limit-direction arrows);
* inference views -- :func:`plot_exclusion_map` (the "ruled-out region" of a 2-D slice
  of parameter space), :func:`plot_ion_ladder` (predicted versus observed columns per
  ion, sorted by creation energy, with posterior draws), :func:`plot_cloudy_corner`
  (sampled + derived quantities through :func:`tahr.plotting.plot_corner`),
  :func:`plot_posterior_predictive`, :func:`plot_temperature_check`;
* sample view -- :func:`plot_sample_summary`.

Conventions follow :mod:`tahr.plotting`: no rcParams changes, explicit colours, every
function accepts ``ax``/``save_path`` (a path or a sequence of paths, rendered once, saved
with ``dpi=140, bbox_inches="tight"``) and returns the figure.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .derived import LOG_KPC_CM
from .grid import IonGrid
from .interp import MultilinearInterpolator
from .observations import SystemObs
from .species import creation_energy_ev, element_of, parse_ion

__all__ = [
    "plot_grid_map",
    "plot_grid_map_panels",
    "plot_ion_curves",
    "plot_fion_vs_T",
    "plot_ratio_map",
    "plot_exclusion_map",
    "plot_ion_ladder",
    "plot_cloudy_corner",
    "plot_posterior_predictive",
    "plot_temperature_check",
    "plot_sample_summary",
    "save_standard_figures",
    "ion_label",
    "axis_label",
]

_COMPONENT_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:cyan", "tab:olive", "tab:pink", "tab:gray")
_ION_COLORS = {
    "HI": "black", "CII": "tab:brown", "CIII": "tab:orange", "CIV": "tab:green", "NII": "tab:pink", "NIII": "tab:olive",
    "NV": "tab:cyan", "OII": "tab:gray", "OIII": "gold", "OIV": "darkgoldenrod", "OVI": "tab:red", "SiII": "tab:purple",
    "SiIII": "mediumorchid", "SiIV": "tab:blue", "NeVIII": "crimson", "MgII": "sienna", "FeII": "darkred",
}
_AXIS_LABELS = {
    "logZ": r"$\log\,(Z/Z_\odot)$",
    "lognH": r"$\log\,(n_{\rm H}/{\rm cm^{-3}})$",
    "logNHI": r"$\log\,[N({\rm H\,I})/{\rm cm^{-2}}]$",
    "logNH": r"$\log\,(N_{\rm H}/{\rm cm^{-2}})$",
    "logT": r"$\log\,(T/{\rm K})$",
    "z": r"$z$",
    "logU": r"$\log\,U$",
    "logL_kpc": r"$\log\,(L/{\rm kpc})$",
    "logM_msun": r"$\log\,(M/M_\odot)$",
    "logP_k": r"$\log\,[(P/k)/({\rm K\,cm^{-3}})]$",
    "logNH_total": r"$\log\,(N_{\rm H}/{\rm cm^{-2}})$",
}


def ion_label(ion: str) -> str:
    """``"CIV"`` -> ``"C IV"``."""
    try:
        el, k = parse_ion(ion)
    except ValueError:
        return ion
    import roman

    return f"{el} {roman.toRoman(k)}"


def axis_label(name: str) -> str:
    if name in _AXIS_LABELS:
        return _AXIS_LABELS[name]
    m = re.match(r"^(.*)_(logZ|lognH|logNHI|logNH|logT|logU|logL_kpc|logM_msun|logP_k)$", name)
    if m:
        return f"{m.group(1)}: {_AXIS_LABELS[m.group(2)]}"
    m = re.match(r"^(.*)_\[(\w+)/(\w+)\]$", name)
    if m:
        return f"{m.group(1)}: [{m.group(2)}/{m.group(3)}]"
    return name


def _save(fig, save_path) -> None:
    if not save_path:
        return
    paths = [save_path] if isinstance(save_path, str) else list(save_path)
    for p in paths:
        fig.savefig(p, dpi=140, bbox_inches="tight")


def _ion_color(ion: str, i: int) -> str:
    return _ION_COLORS.get(ion, _COMPONENT_COLORS[i % len(_COMPONENT_COLORS)])


def _slice_to(grid: IonGrid, keep: Sequence[str], fixed: Mapping[str, float] | None) -> IonGrid:
    fixed = dict(fixed or {})
    g = grid
    for name in grid.axis_names:
        if name in keep:
            continue
        if name in fixed:
            g = g.select_z(fixed[name]) if name == "z" else g.slice(**{name: fixed[name]})
        elif len(grid.axes[name]) == 1:
            g = g.slice(**{name: float(grid.axes[name][0])})
        else:
            raise ValueError(f"axis {name!r} must be fixed (fixed={list(fixed)}) or be the plotted axis")
    if tuple(g.axis_names) != tuple(n for n in grid.axis_names if n in keep):
        raise ValueError(f"unexpected remaining axes {g.axis_names}")
    return g


def _fine_field(g2: IonGrid, arr: np.ndarray, x: str, y: str, n_fine: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate a 2-D grid array (axes in grid order) onto a fine ``(y, x)`` mesh."""
    ax_x, ax_y = g2.axes[x], g2.axes[y]
    xf = np.linspace(ax_x[0], ax_x[-1], n_fine)
    yf = np.linspace(ax_y[0], ax_y[-1], n_fine)
    order = list(g2.axis_names)
    vals = arr if order == [x, y] else arr.T  # -> (x, y)
    interp = MultilinearInterpolator([ax_x, ax_y], vals[..., None])
    X, Y = np.meshgrid(xf, yf)  # (y, x)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    field = interp(pts)[0][:, 0].reshape(X.shape)
    return xf, yf, field


def _obs_levels(obs: SystemObs | None, component: str | None) -> dict[str, dict[str, float]]:
    """{ion: summary} for the contour overlays."""
    if obs is None:
        return {}
    comp = obs.component(component) if component else obs.components[0]
    return {ion: {"kind": o.kind, **o.summary} for ion, o in comp.ions.items() if o.kind != "predicted"}


# ----------------------------------------------------------------------------- grid views
def plot_grid_map(
    grid: IonGrid,
    *,
    x: str = "lognH",
    y: str = "logZ",
    fixed: Mapping[str, float] | None = None,
    shade: str | None = None,
    contours: Mapping[str, float | Sequence[float]] | None = None,
    obs: SystemObs | None = None,
    component: str | None = None,
    offsets: Mapping[str, float] | None = None,
    length_contours: Sequence[float] = (0.0, 1.0, 2.0),
    length_hatch_kpc: float | None = None,
    n_fine: int = 200,
    cmap: str = "viridis",
    ax=None,
    save_path=None,
    title: str | None = None,
    legend: bool = True,
):
    """2-D map of one species with contours of others at their observed values.

    ``fixed`` pins every other axis (a single-valued ``z`` is taken automatically). Contour
    levels come from ``contours`` (ion -> level or levels) and/or from the observations of
    ``component`` in ``obs`` (detections as a filled 16-84% band, limits as dashed lines, flat
    ranges as a light band between dash-dotted edges).
    ``offsets`` shifts the columns of an element by a constant dex (``{"O": +0.3}``), the
    abundance-ratio rows of the legacy figure. Cloud-size contours ``log L/kpc`` use
    ``logNH_total``; ``length_hatch_kpc`` hatches the region where the cloud is larger.
    """
    g2 = _slice_to(grid, (x, y), fixed)
    offsets = dict(offsets or {})
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.6))
    else:
        fig = ax.figure

    def field(ion: str):
        arr = g2.column(ion) + offsets.get(element_of(ion), 0.0)
        return _fine_field(g2, arr, x, y, n_fine)

    if shade is not None:
        xf, yf, F = field(shade)
        pcm = ax.pcolormesh(xf, yf, F, cmap=cmap, shading="auto")
        cb = fig.colorbar(pcm, ax=ax, pad=0.02)
        cb.set_label(f"log N({ion_label(shade)})")

    levels: dict[str, dict[str, Any]] = {}
    for ion, lev in (contours or {}).items():
        levels[ion] = {"kind": "det", "value": None, "levels": list(np.atleast_1d(lev))}
    for ion, s in _obs_levels(obs, component).items():
        if ion in levels:
            continue
        if s["kind"] in ("det", "samples"):
            levels[ion] = {"kind": "det", "levels": [s["lo"], s["hi"]], "value": s["value"]}
        elif s["kind"] == "range":
            levels[ion] = {"kind": "range", "levels": [s["lo"], s["hi"]], "value": None}
        else:
            levels[ion] = {"kind": s["kind"], "levels": [s["value"]], "value": s["value"]}
    handles = []
    for i, (ion, spec) in enumerate(levels.items()):
        if not g2.has(ion):
            continue
        col = _ion_color(ion, i)
        xf, yf, F = field(ion)
        lev = sorted(spec["levels"])
        if spec["kind"] == "det" and len(lev) == 2:
            ax.contourf(xf, yf, F, levels=lev, colors=[col], alpha=0.25)
            ax.contour(xf, yf, F, levels=lev, colors=[col], linewidths=0.8)
            if spec.get("value") is not None:
                ax.contour(xf, yf, F, levels=[spec["value"]], colors=[col], linewidths=1.4)
        elif spec["kind"] == "range":
            ax.contourf(xf, yf, F, levels=lev, colors=[col], alpha=0.10)
            ax.contour(xf, yf, F, levels=lev, colors=[col], linewidths=1.2, linestyles="-.")
        else:
            ls = "--" if spec["kind"] in ("upper", "lower") else "-"
            ax.contour(xf, yf, F, levels=lev, colors=[col], linewidths=1.4, linestyles=ls)
        ls = {"upper": "--", "lower": "--", "range": "-."}.get(spec["kind"], "-")
        label = ion_label(ion) + {"upper": " (limit)", "lower": " (limit)", "range": " (flat range)"}.get(spec["kind"], "")
        handles.append(plt.Line2D([], [], color=col, lw=1.4, ls=ls, label=label))

    if "logNH_total" in g2.extras and (length_contours or length_hatch_kpc):
        xf, yf, NH = _fine_field(g2, g2.extras["logNH_total"], x, y, n_fine)
        if x == "lognH":
            nh = np.broadcast_to(xf[None, :], NH.shape)
        elif y == "lognH":
            nh = np.broadcast_to(yf[:, None], NH.shape)
        else:
            nh = None
        if nh is not None:
            logL = NH - nh - LOG_KPC_CM
            if length_contours:
                cs = ax.contour(xf, yf, logL, levels=list(length_contours), colors="0.35", linewidths=0.7, linestyles=":")
                ax.clabel(cs, fmt=lambda v: f"{10 ** v:g} kpc", fontsize=7)
            if length_hatch_kpc is not None:
                ax.contourf(xf, yf, logL, levels=[math.log10(length_hatch_kpc), 99.0], colors="none", hatches=["////"])
                ax.contour(xf, yf, logL, levels=[math.log10(length_hatch_kpc)], colors="0.5", linewidths=1.0)
                handles.append(plt.Rectangle((0, 0), 1, 1, fill=False, hatch="////", edgecolor="0.5", label=f"L > {length_hatch_kpc:g} kpc"))
    ax.set_xlabel(axis_label(x))
    ax.set_ylabel(axis_label(y))
    parts = [f"{axis_label(k)}={v:g}" for k, v in (fixed or {}).items()]
    parts += [f"[{el}/ref]={v:+g}" for el, v in offsets.items()]
    ax.set_title(title if title is not None else ", ".join(parts), fontsize=9)
    if legend and handles:
        ax.legend(handles=handles, fontsize=7, loc="best")
    _save(fig, save_path)
    return fig


def plot_grid_map_panels(
    grid: IonGrid,
    *,
    cols: tuple[str, Sequence[float]],
    rows: tuple[str, Sequence[float]] | None = None,
    fixed: Mapping[str, float] | None = None,
    width_per_col: float = 4.2,
    height_per_row: float = 3.4,
    save_path=None,
    **kwargs,
):
    """Matrix of :func:`plot_grid_map` panels. ``cols=("logNHI", [15, 16, 17])`` walks an
    axis; ``rows=("offset:O", [-0.5, 0, 0.5])`` walks an abundance offset (legacy [O/C] rows)."""
    col_name, col_vals = cols
    row_name, row_vals = rows if rows is not None else ("", [None])
    nr, nc = len(row_vals), len(col_vals)
    fig, axes = plt.subplots(nr, nc, figsize=(width_per_col * nc, height_per_row * nr), squeeze=False)
    base_fixed = dict(fixed or {})
    base_off = dict(kwargs.pop("offsets", {}) or {})
    for r, rv in enumerate(row_vals):
        for c, cv in enumerate(col_vals):
            fx, off = dict(base_fixed), dict(base_off)
            if col_name.startswith("offset:"):
                off[col_name.split(":", 1)[1]] = cv
            else:
                fx[col_name] = cv
            if rv is not None:
                if row_name.startswith("offset:"):
                    off[row_name.split(":", 1)[1]] = rv
                else:
                    fx[row_name] = rv
            plot_grid_map(grid, fixed=fx, offsets=off, ax=axes[r, c], legend=(r == 0 and c == nc - 1), **kwargs)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_ion_curves(
    grid: IonGrid,
    *,
    x: str = "lognH",
    fixed: Mapping[str, float] | None = None,
    species: Sequence[str] | None = None,
    quantity: str = "logN",
    obs: SystemObs | None = None,
    component: str | None = None,
    offsets: Mapping[str, float] | None = None,
    n_fine: int = 300,
    ax=None,
    save_path=None,
    title: str | None = None,
):
    """log N (or ``quantity="fion"``: log ion fraction) of several species along one axis.

    Observations of ``component`` are drawn as horizontal bands (detections), as a dashed
    line with an arrow towards the allowed side (limits), or as a light band between
    dash-dotted edges (flat ranges).
    """
    g1 = _slice_to(grid, (x,), fixed)
    species = tuple(species) if species is not None else g1.species
    offsets = dict(offsets or {})
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
    else:
        fig = ax.figure
    ax_x = g1.axes[x]
    xf = np.linspace(ax_x[0], ax_x[-1], n_fine)
    for i, ion in enumerate(species):
        if quantity == "fion":
            yv = g1.ion_fraction(ion)
        else:
            yv = g1.column(ion) + offsets.get(element_of(ion), 0.0)
        yf = np.interp(xf, ax_x, yv)
        ax.plot(xf, yf, color=_ion_color(ion, i), lw=1.6, label=ion_label(ion))
    for i, (ion, s) in enumerate(_obs_levels(obs, component).items()):
        if ion not in species or quantity == "fion":
            continue
        col = _ion_color(ion, species.index(ion))
        if s["kind"] in ("det", "samples"):
            ax.axhspan(s["lo"], s["hi"], color=col, alpha=0.15)
        elif s["kind"] == "upper":
            ax.axhline(s["value"], color=col, ls="--", lw=1.0)
            ax.annotate("", xy=(ax_x[0] + 0.1 * (ax_x[-1] - ax_x[0]), s["value"] - 0.4), xytext=(ax_x[0] + 0.1 * (ax_x[-1] - ax_x[0]), s["value"]),
                        arrowprops=dict(arrowstyle="->", color=col))
        elif s["kind"] == "lower":
            ax.axhline(s["value"], color=col, ls="--", lw=1.0)
            ax.annotate("", xy=(ax_x[0] + 0.1 * (ax_x[-1] - ax_x[0]), s["value"] + 0.4), xytext=(ax_x[0] + 0.1 * (ax_x[-1] - ax_x[0]), s["value"]),
                        arrowprops=dict(arrowstyle="->", color=col))
        elif s["kind"] == "range":
            ax.axhspan(s["lo"], s["hi"], color=col, alpha=0.08)
            for edge in (s["lo"], s["hi"]):
                ax.axhline(edge, color=col, ls="-.", lw=1.0)
    ax.set_xlabel(axis_label(x))
    ax.set_ylabel(r"$\log f_{\rm ion}$" if quantity == "fion" else r"$\log\,(N/{\rm cm^{-2}})$")
    ax.set_title(title if title is not None else ", ".join(f"{axis_label(k)}={v:g}" for k, v in (fixed or {}).items()), fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.25)
    _save(fig, save_path)
    return fig


def plot_fion_vs_T(grid: IonGrid, species: Sequence[str], *, fixed: Mapping[str, float] | None = None, **kwargs):
    """Ion fractions along the ``logT`` axis of a constant-temperature / CIE grid."""
    if "logT" not in grid.axes:
        raise ValueError("plot_fion_vs_T needs a grid with a logT axis")
    return plot_ion_curves(grid, x="logT", fixed=fixed, species=species, quantity="fion", **kwargs)


def plot_ratio_map(
    grid: IonGrid,
    num: str,
    den: str,
    *,
    x: str = "lognH",
    y: str = "logZ",
    fixed: Mapping[str, float] | None = None,
    obs_ratio: tuple[float, str, float] | None = None,
    levels: Sequence[float] | None = None,
    arrows: bool = True,
    n_fine: int = 200,
    cmap: str = "coolwarm",
    pie_grid: IonGrid | None = None,
    ax=None,
    save_path=None,
):
    """Map of ``log N(num)/N(den)`` with the observed ratio as a contour.

    ``obs_ratio=(value, kind, sigma)`` with ``kind`` in ``det/upper/lower``; for limits
    small arrows on the contour point towards the allowed side (the legacy
    ``add_arrows_to_cs``). With a ``logT`` axis and a PIE grid, the PIE equilibrium
    temperature track is overlaid.
    """
    g2 = _slice_to(grid, (x, y), fixed)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.6))
    else:
        fig = ax.figure
    xf, yf, F = _fine_field(g2, g2.column(num) - g2.column(den), x, y, n_fine)
    pcm = ax.pcolormesh(xf, yf, F, cmap=cmap, shading="auto")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02)
    cb.set_label(f"log N({ion_label(num)}) / N({ion_label(den)})")
    if levels:
        cs = ax.contour(xf, yf, F, levels=list(levels), colors="k", linewidths=0.6)
        ax.clabel(cs, fontsize=7)
    if obs_ratio is not None:
        value, kind, sigma = obs_ratio
        if kind == "det" and sigma:
            ax.contourf(xf, yf, F, levels=[value - sigma, value + sigma], colors=["k"], alpha=0.2)
        cs = ax.contour(xf, yf, F, levels=[value], colors="k", linewidths=1.6, linestyles="--" if kind != "det" else "-")
        if arrows and kind in ("upper", "lower"):
            gy, gx = np.gradient(F, yf, xf)
            sign = -1.0 if kind == "upper" else 1.0
            for path in cs.get_paths() if hasattr(cs, "get_paths") else []:
                v = path.vertices
                if len(v) < 4:
                    continue
                for k in np.linspace(0, len(v) - 1, 6).astype(int)[1:-1]:
                    px, py = v[k]
                    i = int(np.clip(np.searchsorted(yf, py), 0, len(yf) - 1))
                    j = int(np.clip(np.searchsorted(xf, px), 0, len(xf) - 1))
                    dx, dy = sign * gx[i, j], sign * gy[i, j]
                    norm = math.hypot(dx / (xf[-1] - xf[0]), dy / (yf[-1] - yf[0])) or 1.0
                    ax.annotate("", xy=(px + 0.04 * (xf[-1] - xf[0]) * dx / (xf[-1] - xf[0]) / norm, py + 0.04 * (yf[-1] - yf[0]) * dy / (yf[-1] - yf[0]) / norm),
                                xytext=(px, py), arrowprops=dict(arrowstyle="->", color="k", lw=1.0))
    if pie_grid is not None and y == "logT" and "logT" in pie_grid.extras:
        fx = {k: v for k, v in (fixed or {}).items() if k in pie_grid.axis_names}
        p1 = _slice_to(pie_grid, (x,), fx)
        ax.plot(p1.axes[x], p1.extras["logT"], color="white", lw=2.2, ls="-", label="PIE equilibrium T")
        ax.plot(p1.axes[x], p1.extras["logT"], color="k", lw=1.0, ls="--")
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel(axis_label(x))
    ax.set_ylabel(axis_label(y))
    ax.set_title(", ".join(f"{axis_label(k)}={v:g}" for k, v in (fixed or {}).items()), fontsize=9)
    _save(fig, save_path)
    return fig


# ----------------------------------------------------------------------------- inference views
def plot_exclusion_map(
    model,
    obs: SystemObs,
    *,
    x: str,
    y: str,
    fixed: Mapping[str, float] | None = None,
    n_fine: int = 120,
    sigma_levels: Sequence[float] = (1.0, 2.0, 3.0),
    length_contours: Sequence[float] = (0.0, 1.0, 2.0),
    phase: str | None = None,
    ax=None,
    save_path=None,
):
    """Delta-chi^2 map of the log-posterior over two sampled parameters, others fixed.

    ``x``/``y`` are parameter names of ``model`` (``"c0_lognH"``); ``fixed`` gives the other
    parameters (defaults to the centre of their boxes). Contours mark the 1/2/3-sigma
    regions (2 d.o.f.: 2.30, 6.18, 11.83); the region beyond the last level is hatched --
    the "ruled-out" area of the legacy plots. Cloud-size contours are overlaid from the
    model's derived ``{phase}_logL_kpc`` when ``phase`` is given (defaults to the first).
    """
    from .likelihood import LikelihoodTerms

    names = list(model.param_names)
    ix, iy = names.index(x), names.index(y)
    theta0 = model.bounds.mean(axis=1)
    for k, v in (fixed or {}).items():
        theta0[names.index(k)] = v
    xs = np.linspace(model.bounds[ix, 0], model.bounds[ix, 1], n_fine)
    ys = np.linspace(model.bounds[iy, 0], model.bounds[iy, 1], n_fine)
    X, Y = np.meshgrid(xs, ys)
    theta = np.tile(theta0, (X.size, 1))
    theta[:, ix] = X.ravel()
    theta[:, iy] = Y.ravel()
    terms = LikelihoodTerms(obs, model.keys)
    lp = model.log_prior(theta)
    ok = np.isfinite(lp)
    lp[ok] += terms(model.predict(theta[ok]))
    chi2 = -2.0 * (lp - np.nanmax(lp[np.isfinite(lp)]))
    chi2 = chi2.reshape(X.shape)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.6))
    else:
        fig = ax.figure
    from scipy.stats import chi2 as _chi2

    thresholds = [float(_chi2.ppf(math.erf(s / math.sqrt(2.0)), 2)) for s in sigma_levels]
    finite = np.where(np.isfinite(chi2), chi2, thresholds[-1] * 10)
    pcm = ax.pcolormesh(xs, ys, np.minimum(finite, thresholds[-1] * 1.5), cmap="magma_r", shading="auto")
    fig.colorbar(pcm, ax=ax, pad=0.02, label=r"$\Delta\chi^2$")
    cs = ax.contour(xs, ys, finite, levels=thresholds, colors=["white", "0.8", "0.6"], linewidths=1.2)
    ax.clabel(cs, fmt={t: f"{s:g}σ" for t, s in zip(thresholds, sigma_levels)}, fontsize=7)
    ax.contourf(xs, ys, finite, levels=[thresholds[-1], 1e9], colors="none", hatches=["////"])
    if length_contours:
        ph = phase or model.phases[0].label
        der = model.derived(theta)
        key = f"{ph}_logL_kpc"
        if key in der:
            L = der[key].reshape(X.shape)
            csl = ax.contour(xs, ys, L, levels=list(length_contours), colors="cyan", linewidths=0.7, linestyles=":")
            ax.clabel(csl, fmt=lambda v: f"{10 ** v:g} kpc", fontsize=7)
    ax.set_xlabel(axis_label(x))
    ax.set_ylabel(axis_label(y))
    ax.set_title(", ".join(f"{axis_label(k)}={v:g}" for k, v in (fixed or {}).items()), fontsize=9)
    _save(fig, save_path)
    return fig


def _observed_summaries(result, obs: SystemObs | None) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if obs is not None:
        for c in obs.components:
            for ion, o in c.ions.items():
                out[(c.label, ion)] = {"kind": o.kind, **o.summary}
        return out
    for c in result.obs_spec.get("components", []):
        for ion, d in c.get("ions", {}).items():
            out[(c["label"], ion)] = dict(d)
    return out


def _draw_observed(ax, xpos: float, s: Mapping[str, Any], color: str, *, size: float = 6.0, two_sigma: bool = True) -> None:
    """Observed column: square + 1-sigma bar (thick), 2-sigma bar (thin, lighter) when the
    summary carries ``lo2``/``hi2``; limits as arrows; a flat range as a shaded bar from
    ``lo`` to ``hi`` with a tick at each edge."""
    kind = s.get("kind")
    val = s.get("value")
    if kind in ("det", "samples") and val is not None and np.isfinite(val):
        lo, hi = s.get("lo", val), s.get("hi", val)
        lo2, hi2 = s.get("lo2"), s.get("hi2")
        if two_sigma and lo2 is not None and hi2 is not None and np.isfinite(lo2) and np.isfinite(hi2):
            ax.errorbar([xpos], [val], yerr=[[max(val - lo2, 0.0)], [max(hi2 - val, 0.0)]], fmt="none", ecolor=color,
                        elinewidth=0.9, alpha=0.45, capsize=2, zorder=4)
        ax.errorbar([xpos], [val], yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]], fmt="s", color=color, ms=size,
                    elinewidth=2.0, capsize=3, zorder=5)
    elif kind == "upper" and val is not None:
        ax.plot([xpos], [val], marker="v", color=color, ms=size + 1, zorder=5)
        ax.annotate("", xy=(xpos, val - 0.35), xytext=(xpos, val), arrowprops=dict(arrowstyle="->", color=color, lw=1.2))
    elif kind == "lower" and val is not None:
        ax.plot([xpos], [val], marker="^", color=color, ms=size + 1, zorder=5)
        ax.annotate("", xy=(xpos, val + 0.35), xytext=(xpos, val), arrowprops=dict(arrowstyle="->", color=color, lw=1.2))
    elif kind == "range" and s.get("lo") is not None and s.get("hi") is not None:
        lo, hi = s["lo"], s["hi"]
        ax.plot([xpos, xpos], [lo, hi], color=color, lw=size, alpha=0.3, solid_capstyle="butt", zorder=3)
        ax.plot([xpos, xpos], [lo, hi], marker="_", ls="none", color=color, ms=size + 4, mew=1.6, zorder=5)
    elif kind == "predicted":
        ax.plot([xpos], [np.nan], marker="o", mfc="none", color=color)


def plot_ion_ladder(
    result,
    obs: SystemObs | None = None,
    *,
    n_draws: int = 100,
    show_sum: bool = False,
    components: Sequence[str] | None = None,
    ax=None,
    save_path=None,
    seed: int = 0,
    ylim: tuple[float, float] | None = None,
    title: str | None = None,
):
    """Predicted (posterior draws + median) versus observed columns, ions sorted by
    creation energy; observed detections as error bars, limits as arrows."""
    keys = [tuple(k.split("/", 1)) for k in result.predicted]
    comps = list(dict.fromkeys(c for c, _ in keys))
    if components is not None:
        comps = [c for c in comps if c in components]
    ions = sorted({ion for _, ion in keys}, key=lambda i: (creation_energy_ev(i), i))
    xpos = {ion: i for i, ion in enumerate(ions)}
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6.0, 0.8 * len(ions) + 2.5), 4.4))
    else:
        fig = ax.figure
    rng = np.random.default_rng(seed)
    observed = _observed_summaries(result, obs)
    n_comp = len(comps)
    width = 0.7 / max(n_comp, 1)
    total: dict[str, list[np.ndarray]] = {}
    for ci, comp in enumerate(comps):
        color = _COMPONENT_COLORS[ci % len(_COMPONENT_COLORS)]
        off = (ci - (n_comp - 1) / 2.0) * width
        xs, meds, lo, hi = [], [], [], []
        draws_x, draws_y = [], []
        for ion in ions:
            key = f"{comp}/{ion}"
            if key not in result.predicted:
                continue
            flat = np.asarray(result.predicted[key]).reshape(-1)
            flat = flat[np.isfinite(flat)]
            if flat.size == 0:
                continue
            total.setdefault(ion, []).append(flat)
            q = np.quantile(flat, [0.16, 0.5, 0.84])
            xs.append(xpos[ion] + off)
            meds.append(q[1])
            lo.append(q[0])
            hi.append(q[2])
            if n_draws:
                idx = rng.choice(flat.size, min(n_draws, flat.size), replace=False)
                draws_x.append(np.full(idx.size, xpos[ion] + off))
                draws_y.append(flat[idx])
        if draws_x:
            ax.scatter(np.concatenate(draws_x), np.concatenate(draws_y), s=4, color=color, alpha=0.12, zorder=2, linewidths=0)
        ax.errorbar(xs, meds, yerr=[np.array(meds) - np.array(lo), np.array(hi) - np.array(meds)], fmt="o", color=color,
                    ms=4, capsize=2, lw=1.0, zorder=4, label=f"{comp} (model)")
        for ion in ions:
            s = observed.get((comp, ion))
            if s is not None:
                _draw_observed(ax, xpos[ion] + off, s, color)
    if show_sum and n_comp > 1:
        xs, ys = [], []
        for ion in ions:
            if ion in total:
                n = min(len(a) for a in total[ion])
                summed = np.log10(np.sum([10.0 ** a[:n] for a in total[ion]], axis=0))
                xs.append(xpos[ion])
                ys.append(np.median(summed))
        ax.plot(xs, ys, "k--", lw=1.0, label="sum of components")
    ax.set_xticks(range(len(ions)))
    ax.set_xticklabels([ion_label(i) for i in ions], rotation=45, ha="right")
    ax.set_ylabel(r"$\log\,(N/{\rm cm^{-2}})$")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7, loc="best")
    has_range = any(s.get("kind") == "range" for s in observed.values())
    ax.set_title(title or ("ions ordered by creation energy; squares = observed (thick 1σ, thin 2σ), arrows = limits"
                           + ("; shaded bars = flat ranges" if has_range else "")), fontsize=9)
    _save(fig, save_path)
    return fig


class _CornerShim:
    def __init__(self, samples: dict[str, np.ndarray], names: Sequence[str]):
        self.samples_physical = samples
        self.samples_raw_named = samples
        self.free_param_names = tuple(names)
        self.main_absorber_indices = ()


def plot_cloudy_corner(result, *, params: Sequence[str] | None = None, derived: Sequence[str] = ("logL_kpc", "logT", "logU"),
                       phases: Sequence[str] | None = None, save_path=None, **corner_kwargs):
    """Corner plot of the sampled parameters plus derived quantities (``{phase}_<name>``)."""
    from tahr.plotting import plot_corner

    thin = int(result.derived_thin)
    samples: dict[str, np.ndarray] = {}
    names: list[str] = []
    for name in (params if params is not None else result.free_param_names):
        arr = np.asarray(result.samples_physical[name])[:, ::thin]
        samples[name] = arr
        names.append(name)
    n_thin = next(iter(samples.values())).shape[1] if samples else None
    phase_labels = phases if phases is not None else [p["label"] for p in result.model_spec.get("phases", [])]
    for ph in phase_labels:
        for d in derived:
            key = f"{ph}_{d}"
            if key in result.derived:
                arr = np.asarray(result.derived[key])
                if n_thin is not None and arr.shape[1] != n_thin:
                    arr = arr[:, :n_thin]
                samples[key] = arr
                names.append(key)
    for key in ("total_logL_kpc", "total_logNH"):
        if key in result.derived and "total" in derived:
            samples[key] = np.asarray(result.derived[key])
            names.append(key)
    kwargs = {"labels": [axis_label(n) for n in names]}
    kwargs.update(corner_kwargs)
    return plot_corner(_CornerShim(samples, names), params=names, save_path=save_path, **kwargs)


def plot_posterior_predictive(result, obs: SystemObs | None = None, *, ax=None, save_path=None, title: str | None = None):
    """Violin of each predicted column with the observed value/limit overlaid."""
    keys = list(result.predicted)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * len(keys) + 2.0), 4.2))
    else:
        fig = ax.figure
    observed = _observed_summaries(result, obs)
    data, positions, colors = [], [], []
    comps = list(dict.fromkeys(k.split("/", 1)[0] for k in keys))
    for i, key in enumerate(keys):
        flat = np.asarray(result.predicted[key]).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size < 2:
            continue
        data.append(flat)
        positions.append(i)
        colors.append(_COMPONENT_COLORS[comps.index(key.split("/", 1)[0]) % len(_COMPONENT_COLORS)])
    if data:
        parts = ax.violinplot(data, positions=positions, showmedians=True, widths=0.8)
        for body, col in zip(parts["bodies"], colors):
            body.set_facecolor(col)
            body.set_alpha(0.35)
    for i, key in enumerate(keys):
        comp, ion = key.split("/", 1)
        s = observed.get((comp, ion))
        if s is not None:
            _draw_observed(ax, i, s, "k", size=5.0)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{k.split('/', 1)[0]}\n{ion_label(k.split('/', 1)[1])}" for k in keys], fontsize=7)
    ax.set_ylabel(r"$\log\,(N/{\rm cm^{-2}})$")
    ax.grid(alpha=0.25, axis="y")
    ax.set_title(title or "posterior predictive columns (violins) vs observed (black)", fontsize=9)
    _save(fig, save_path)
    return fig


def plot_temperature_check(result, obs: SystemObs | None = None, *, voigt_logT: Mapping[str, np.ndarray] | None = None,
                           ax=None, save_path=None):
    """PIE temperatures of each phase versus the Voigt-fit temperature samples, if available.

    ``voigt_logT`` maps a phase label to log T samples; otherwise ``obs.components[i].extra["logT"]``
    is used when present.
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
    else:
        fig = ax.figure
    phases = [p["label"] for p in result.model_spec.get("phases", [])]
    voigt = dict(voigt_logT or {})
    if obs is not None:
        for c in obs.components:
            if "logT" in c.extra and c.label not in voigt:
                voigt[c.label] = np.asarray(c.extra["logT"])
    for i, ph in enumerate(phases):
        key = f"{ph}_logT"
        color = _COMPONENT_COLORS[i % len(_COMPONENT_COLORS)]
        if key in result.derived:
            flat = np.asarray(result.derived[key]).reshape(-1)
            ax.hist(flat[np.isfinite(flat)], bins=40, histtype="step", color=color, lw=1.5, density=True, label=f"{ph}: PIE T")
        if ph in voigt:
            v = np.asarray(voigt[ph]).reshape(-1)
            ax.hist(v[np.isfinite(v)], bins=40, histtype="stepfilled", color=color, alpha=0.25, density=True, label=f"{ph}: Voigt T")
    ax.set_xlabel(axis_label("logT"))
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    _save(fig, save_path)
    return fig


def plot_sample_summary(table, *, x: str = "d_over_Rvir", y: str = "logZ", label_col: str = "name",
                        limits: bool = True, ax=None, save_path=None, annotate: bool = False):
    """Sample-wide scatter of a posterior quantity: ``<y>_median`` with ``<y>_q16/<y>_q84``
    error bars; rows with ``<y>_constrained == False`` are drawn as upper limits at ``<y>_q95``."""
    import pandas as pd  # noqa: F401

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
    else:
        fig = ax.figure
    med, q16, q84 = table[f"{y}_median"], table[f"{y}_q16"], table[f"{y}_q84"]
    constrained = table[f"{y}_constrained"].astype(bool) if f"{y}_constrained" in table.columns else np.ones(len(table), bool)
    xs = table[x]
    det = constrained.values
    ax.errorbar(xs[det], med[det], yerr=[med[det] - q16[det], q84[det] - med[det]], fmt="o", color="tab:blue", ms=5, capsize=2, label="constrained")
    if limits and (~det).any():
        ylim = table[f"{y}_q95"] if f"{y}_q95" in table.columns else q84
        ax.plot(xs[~det], ylim[~det], "v", color="tab:red", ms=6, label="upper limit (95%)")
    if annotate and label_col in table.columns:
        for xi, yi, lab in zip(xs, med, table[label_col]):
            ax.annotate(str(lab), (xi, yi), fontsize=6, alpha=0.7)
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(axis_label(y))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    _save(fig, save_path)
    return fig


def save_standard_figures(result, out_dir, *, prefix: str = "cloudy", formats=("png",), obs: SystemObs | None = None) -> list[str]:
    """Ladder, corner and posterior-predictive figures for a result; returns the paths written."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name, fn in (("ladder", lambda: plot_ion_ladder(result, obs)), ("corner", lambda: plot_cloudy_corner(result)),
                     ("ppc", lambda: plot_posterior_predictive(result, obs))):
        paths = [str(out_dir / f"{prefix}_{name}.{ext}") for ext in formats]
        fig = fn()
        _save(fig, paths)
        plt.close(fig)
        written.extend(paths)
    return written
