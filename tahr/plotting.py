"""Plotting utilities beyond the lightweight :func:`tahr.quicklook.quicklook`.

This module provides:

* :func:`plot_ion_panels` — multi-panel velocity-space view of every (line, z)
  in a fit, with main-absorber ions on top and contaminants below.
* :func:`plot_corner` — corner plot of NUTS posterior samples (requires
  :mod:`corner`).
* :func:`plot_nuts_diagnostics` — R-hat, ESS, trace, and sampler stats from a
  :class:`tahr.nuts.NUTSResult`.

The plotting functions are intentionally pure-Python (numpy / matplotlib);
JAX-side work is done by the callers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from ._constants import C_KMS
from .atomic import CATALOG
from .bijectors import bounded
from .pipeline import AbsorptionPipeline
from .spectrum import Spectrum
from .windows import LineWindowSet

if TYPE_CHECKING:  # pragma: no cover
    # MCMCResult carries the same fields the plotters read (samples_physical,
    # samples_raw, free_param_names, diagnostics, ...); aliased for the hints.
    from .mcmc.result import MCMCResult as NUTSResult

__all__ = ["plot_ion_panels", "plot_corner", "plot_nuts_diagnostics"]

# Component-overlay colours for plot_ion_panels, chosen to stay distinct from
# the total-model curve (red) and the data (black).
_COMPONENT_COLORS = (
    "tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown",
    "tab:cyan", "tab:olive", "tab:pink", "tab:gray",
)


# ----------------------------------------------------------------------------
# Ion-velocity panels
# ----------------------------------------------------------------------------


def _collect_lines(absorbers, indices):
    """Return a set of (tempname, z) covered by the given absorbers."""
    out = set()
    for idx in indices:
        if not (0 <= idx < len(absorbers)):
            continue
        a = absorbers[idx]
        for tn in a.line_tempnames:
            out.add((tn, float(a.z)))
    return out


def _section_panels(
    windows: LineWindowSet,
    main_keys: set[tuple[str, float]],
) -> tuple[list, list]:
    """Split windows into (main_panels, contaminant_panels) preserving order."""
    main_panels, cont_panels = [], []
    for w in windows.windows:
        key = (w.tempname, float(w.z))
        if key in main_keys:
            main_panels.append(w)
        else:
            cont_panels.append(w)
    return main_panels, cont_panels


def _draw_panel(
    ax,
    wave_aa: np.ndarray,
    flux: np.ndarray,
    sigma: np.ndarray,
    model_full: np.ndarray,
    mask: np.ndarray,
    lam_rest: float,
    z: float,
    vrange_kms: float,
    tempname: str,
    component_specs: Sequence = (),
    model_draws=None,
):
    """Draw the data + model + mask shading for one (line, z) panel.

    ``component_specs`` is an optional sequence of ``(label, color, model)``
    triples; each component model is overplotted as a thin coloured line
    beneath the total model.
    """
    lam_center = lam_rest * (1.0 + z)
    v = (wave_aa - lam_center) / lam_center * C_KMS
    in_view = np.abs(v) <= vrange_kms
    if not np.any(in_view):
        ax.text(0.5, 0.5, f"{tempname} z={z:.4f}: no data",
                transform=ax.transAxes, ha="center", va="center", fontsize=8)
        ax.set_xlim(-vrange_kms, vrange_kms)
        ax.set_ylim(-0.15, 1.45)
        return

    vw = v[in_view]
    fw = flux[in_view]
    sw = sigma[in_view]
    mw = model_full[in_view]
    mask_w = mask[in_view]

    ax.fill_between(vw, fw - sw, fw + sw, step="mid",
                    color="gray", alpha=0.3, edgecolor="none")
    ax.step(vw, fw, where="mid", color="black", lw=0.7, alpha=0.95)
    # Posterior band, drawn UNDER the model curves: 68% and 95% of the draws.
    if model_draws is not None and len(model_draws):
        dw = np.asarray(model_draws)[:, in_view]
        for lo_q, hi_q, alpha in ((2.5, 97.5, 0.18), (16.0, 84.0, 0.32)):
            ax.fill_between(vw, np.percentile(dw, lo_q, axis=0),
                            np.percentile(dw, hi_q, axis=0),
                            color="tab:purple", alpha=alpha, lw=0, zorder=1.5)
    # Individual absorber contributions (thin), then the total model on top.
    for _label, color, comp in component_specs:
        ax.plot(vw, comp[in_view], color=color, lw=0.8, alpha=0.85)
    ax.plot(vw, mw, color="tab:red", lw=1.4, alpha=0.9)
    # Mask shading bar at top
    if mask_w.any():
        mi = mask_w.astype(int)
        edges = np.diff(mi, prepend=0, append=0)
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            ax.axvspan(vw[s], vw[min(e - 1, len(vw) - 1)],
                       ymin=0.93, ymax=0.99, color="tab:blue", alpha=0.6, lw=0)

    ax.set_xlim(-vrange_kms, vrange_kms)
    ax.set_ylim(-0.15, 1.45)
    ax.axhline(1.0, color="gray", lw=0.4, ls=":")
    ax.axhline(0.0, color="gray", lw=0.4, ls=":")
    ax.axvline(0.0, color="gray", lw=0.4, ls=":")
    label = f"{tempname}  λ={lam_center:.2f}  z={z:.4f}"
    ax.text(0.02, 0.93, label, transform=ax.transAxes, fontsize=8,
            ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      alpha=0.75, edgecolor="none"))


def _evaluate_model(pipeline: AbsorptionPipeline, wave_aa: np.ndarray) -> np.ndarray:
    """Evaluate the pipeline at the given wavelengths on the host."""
    out = pipeline(jnp.asarray(wave_aa))
    return np.asarray(out, dtype=np.float64)


def plot_ion_panels(
    pipeline: AbsorptionPipeline,
    spectrum: Spectrum,
    windows: LineWindowSet,
    *,
    main_absorber_indices: Sequence[int] = (0,),
    show_components: bool = False,
    model_draws=None,
    normalize_by=None,
    normalize: bool | None = None,
    vrange_kms: float = 300.0,
    cols: int = 3,
    width_per_col: float = 3.6,
    height_per_row: float = 1.7,
    save_path: str | None = None,
    suptitle: str | None = None,
    catalog=None,
) -> plt.Figure:
    """Plot ±``vrange_kms`` velocity panels for every (line, z) in ``windows``.

    "Main absorber" lines (those belonging to any absorber in
    ``main_absorber_indices``) are drawn in the top section. All remaining
    lines — contaminants, LLS, etc. — are drawn in a labeled bottom section,
    separated by a horizontal divider.

    Parameters
    ----------
    pipeline : AbsorptionPipeline
        The fitted pipeline. ``pipeline(spectrum.wave_aa)`` is evaluated once
        on the host to draw the model on every panel.
    spectrum : Spectrum
        The observed spectrum with σ — already normalized, or raw with the
        continuum carried by ``pipeline`` (see ``normalize``).
    windows : LineWindowSet
        The fit windows. One panel per :class:`LineWindow`.
    main_absorber_indices : sequence of int, default ``(0,)``
        Indices into ``pipeline.absorbers`` whose lines are treated as "main".
        Every other line is a contaminant.
    normalize : bool, optional
        Divide data, σ, and every model curve by the **continuum-only model**
        ``LSF(continuum)`` (the pipeline with no absorbers), so all panels read
        as normalized flux on the shared 0-1.4 axis. Default (``None``) turns
        this on whenever ``pipeline.continuum`` is not None — required for a
        joint fit whose raw arms carry their absolute flux scale (MIKE flux is
        ~1e-15 in flux-density units and would otherwise plot as a flat line at
        zero), and harmless for already-normalized data, where the continuum is
        ≈1. Pass ``False`` to plot the raw values.
    show_components : bool, default False
        If True, overplot each main absorber's *individual* model contribution
        — ``LSF(exp(-τ_i) · continuum)`` — as a thin coloured line on every
        panel, with a figure legend keyed by absorber index and fitted
        velocity. The total model remains the thick red curve.
    vrange_kms : float, default 300.0
        Half-width of the velocity x-axis on each panel.
    cols : int, default 3
        Number of columns in each section.
    width_per_col, height_per_row : float
        Per-panel sizing for the figure (in inches).
    save_path : str, optional
        If given, ``fig.savefig(save_path, dpi=140, bbox_inches="tight")``.
    suptitle : str, optional
    catalog : LineCatalog, optional
        Defaults to :data:`tahr.atomic.CATALOG`.

    Returns
    -------
    matplotlib.figure.Figure
        The figure object (also saved if ``save_path`` was given).
    """
    if catalog is None:
        catalog = CATALOG

    main_keys = _collect_lines(pipeline.absorbers, main_absorber_indices)
    main_panels, cont_panels = _section_panels(windows, main_keys)

    # Evaluate model + mask once on the full spectrum.
    wave = np.asarray(spectrum.wave_aa, dtype=np.float64)
    flux = np.asarray(spectrum.flux, dtype=np.float64)
    sigma = np.asarray(spectrum.sigma, dtype=np.float64)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    model = _evaluate_model(pipeline, wave)
    mask = np.asarray(windows.to_pixel_mask(wave), dtype=bool)

    # Optionally evaluate each main absorber's individual model contribution.
    component_specs: list[tuple[str, str, np.ndarray]] = []
    if show_components:
        for j, idx in enumerate(main_absorber_indices):
            if not (0 <= idx < len(pipeline.absorbers)):
                continue
            a = pipeline.absorbers[idx]
            solo = AbsorptionPipeline(
                absorbers=(a,), continuum=pipeline.continuum, lsf=pipeline.lsf
            )
            v_i = float(bounded(jnp.asarray(a.v_raw), a.v_lo, a.v_hi))
            color = _COMPONENT_COLORS[j % len(_COMPONENT_COLORS)]
            component_specs.append(
                (f"abs {idx}  v={v_i:+.0f}", color, _evaluate_model(solo, wave))
            )

    # Display normalization. The continuum-only model — the pipeline with no
    # absorbers, i.e. LSF(continuum) — is exactly "what the model predicts with
    # no absorption", so dividing by it yields the true normalized profile with
    # the LSF's effect on the continuum included. Without this, a joint fit that
    # keeps an arm in its native flux units (MIKE: ~1e-15) draws that arm as a
    # flat line at zero on the normalized axis.
    if normalize is None:
        normalize = pipeline.continuum is not None
    if normalize and (pipeline.continuum is not None or normalize_by is not None):
        if normalize_by is not None:
            denom = np.asarray(normalize_by, dtype=np.float64)
        else:
            cont_only = AbsorptionPipeline(
                absorbers=(), continuum=pipeline.continuum, lsf=pipeline.lsf
            )
            denom = _evaluate_model(cont_only, wave)
        denom = np.where(np.isfinite(denom) & (np.abs(denom) > 0.0), denom, np.nan)
        flux = flux / denom
        sigma = sigma / denom
        model = model / denom
        component_specs = [(lbl, col, m / denom) for lbl, col, m in component_specs]
        if model_draws is not None:
            model_draws = np.asarray(model_draws) / denom[None, :]

    # Layout: top section, divider, bottom section.
    n_main = len(main_panels)
    n_cont = len(cont_panels)
    rows_main = max(1, math.ceil(n_main / cols)) if n_main else 0
    rows_cont = max(1, math.ceil(n_cont / cols)) if n_cont else 0
    # Reserve one "spacer" row between sections, plus a header strip per section.
    has_main = n_main > 0
    has_cont = n_cont > 0
    sec_rows = (1 if has_main else 0) + rows_main + (1 if (has_main and has_cont) else 0) + (1 if has_cont else 0) + rows_cont
    # Header rows are tiny.
    header_h = 0.18
    spacer_h = 0.12
    panel_h = height_per_row
    height_ratios: list[float] = []
    row_kinds: list[str] = []  # "header"|"spacer"|"panel"
    if has_main:
        height_ratios.append(header_h); row_kinds.append("header_main")
        for _ in range(rows_main):
            height_ratios.append(panel_h); row_kinds.append("panel_main")
    if has_main and has_cont:
        height_ratios.append(spacer_h); row_kinds.append("spacer")
    if has_cont:
        height_ratios.append(header_h); row_kinds.append("header_cont")
        for _ in range(rows_cont):
            height_ratios.append(panel_h); row_kinds.append("panel_cont")

    total_h = sum(height_ratios)
    fig = plt.figure(figsize=(width_per_col * cols, total_h))
    gs = GridSpec(
        nrows=len(height_ratios),
        ncols=cols,
        height_ratios=height_ratios,
        figure=fig,
        hspace=0.35,
        wspace=0.22,
    )

    def _make_section(panels, kind, row_offset):
        """Draw the panels of one section starting at gridspec row offset."""
        for i, w in enumerate(panels):
            r, c = divmod(i, cols)
            ax = fig.add_subplot(gs[row_offset + r, c])
            lam_rest = catalog.lookup(w.tempname).lam0_aa
            _draw_panel(
                ax, wave, flux, sigma, model, mask,
                lam_rest=lam_rest, z=float(w.z),
                vrange_kms=vrange_kms, tempname=w.tempname,
                component_specs=component_specs, model_draws=model_draws,
            )
            if (r == rows_main - 1 if kind == "main" else r == rows_cont - 1) and c == cols // 2:
                ax.set_xlabel(f"v − v₀ [km/s]", fontsize=9)
            if c == 0:
                ax.set_ylabel("flux", fontsize=9)
            ax.tick_params(labelsize=8)
        # Hide any unfilled axes
        total_cells = (rows_main if kind == "main" else rows_cont) * cols
        for k in range(len(panels), total_cells):
            r, c = divmod(k, cols)
            ax = fig.add_subplot(gs[row_offset + r, c])
            ax.axis("off")

    # Walk grid to figure out where panels start
    row_offset = 0
    for r, kind in enumerate(row_kinds):
        if kind == "header_main":
            ax_h = fig.add_subplot(gs[r, :])
            ax_h.axis("off")
            ax_h.text(0.0, 0.5, "Main absorber",
                      transform=ax_h.transAxes, fontsize=11,
                      fontweight="bold", va="center", ha="left")
            _make_section(main_panels, "main", row_offset=r + 1)
        elif kind == "spacer":
            ax_sp = fig.add_subplot(gs[r, :])
            ax_sp.axis("off")
            ax_sp.axhline(0.5, color="black", lw=0.8)
        elif kind == "header_cont":
            ax_h = fig.add_subplot(gs[r, :])
            ax_h.axis("off")
            ax_h.text(0.0, 0.5, "Contaminants",
                      transform=ax_h.transAxes, fontsize=11,
                      fontweight="bold", va="center", ha="left")
            _make_section(cont_panels, "cont", row_offset=r + 1)
        row_offset = r + 1

    if component_specs:
        handles = [Line2D([0], [0], color=col, lw=1.6)
                   for _, col, _ in component_specs]
        handles.append(Line2D([0], [0], color="tab:red", lw=1.8))
        labels = [lab for lab, _, _ in component_specs] + ["total model"]
        fig.legend(handles, labels, loc="lower center",
                   bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
                   fontsize=8, frameon=False)

    if suptitle:
        fig.suptitle(suptitle, y=0.995, fontsize=12)

    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# NUTS corner + diagnostics — implementation lives here, but it imports
# corner / arviz lazily so the rest of the package is usable without them.
# ----------------------------------------------------------------------------


def _lazy_corner():
    try:
        import corner  # type: ignore
        return corner
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_corner requires the `corner` package. "
            "Install with `pip install corner`."
        ) from exc


def _lazy_arviz():
    try:
        import arviz as az  # type: ignore
        return az
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_nuts_diagnostics requires `arviz`. "
            "Install with `pip install arviz`."
        ) from exc


def _default_corner_params(nuts_result: "NUTSResult") -> list[str]:
    """Default: keep main-absorber params, drop continuum and contaminant absorbers."""
    keep: list[str] = []
    main_idx = set(nuts_result.main_absorber_indices)
    for name in nuts_result.free_param_names:
        # name is like "absorber_0_N_HI" or "continuum_3_coef0"
        if name.startswith("continuum_"):
            continue
        if name.startswith("absorber_"):
            try:
                idx = int(name.split("_", 2)[1])
            except (IndexError, ValueError):
                idx = -1
            if idx not in main_idx:
                continue
        keep.append(name)
    return keep


def plot_corner(
    nuts_result: "NUTSResult",
    *,
    params: Sequence[str] | None = None,
    physical: bool = True,
    save_path: str | None = None,
    **corner_kwargs,
) -> plt.Figure:
    """Corner plot of NUTS posterior samples.

    Parameters
    ----------
    nuts_result : NUTSResult
        Output of :func:`tahr.nuts.nuts_fit`.
    params : sequence of str, optional
        Parameter names to include. Default: all parameters from the absorbers
        listed in ``nuts_result.main_absorber_indices``, excluding continuum
        knots. Pass an explicit list to override.
    physical : bool, default True
        If True, use samples already mapped through the bijectors
        (``nuts_result.samples_physical``). If False, use raw-space samples.
    save_path : str, optional
    **corner_kwargs : passed to :func:`corner.corner`.
    """
    corner = _lazy_corner()
    if params is None:
        params = _default_corner_params(nuts_result)
    if not params:
        raise ValueError("No parameters selected for corner plot.")

    src = nuts_result.samples_physical if physical else nuts_result.samples_raw_named
    arrays = []
    labels = []
    for name in params:
        if name not in src:
            raise KeyError(f"Parameter {name!r} not in nuts_result samples.")
        a = np.asarray(src[name])
        arrays.append(a.reshape(-1))
        labels.append(_pretty_label(name, physical=physical))
    sample_mat = np.stack(arrays, axis=-1)  # shape (n_chains*n_samples, n_params)

    defaults = dict(
        labels=labels,
        show_titles=True,
        title_kwargs={"fontsize": 9},
        label_kwargs={"fontsize": 10},
        quantiles=[0.16, 0.5, 0.84],
        levels=(0.39, 0.86),
        plot_datapoints=False,
        plot_density=True,
        plot_contours=True,
        fill_contours=True,
        bins=40,
    )
    defaults.update(corner_kwargs)
    fig = corner.corner(sample_mat, **defaults)
    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def _pretty_label(name: str, *, physical: bool) -> str:
    """Format a free parameter name for plot labels."""
    if not physical:
        return name + "  (raw)"
    # absorber_0_N_HI -> "log₁₀ N(HI)₀"
    if name.startswith("absorber_") and "_N_" in name:
        try:
            _, idx, _, ion = name.split("_", 3)
            return f"log₁₀ N({ion})$_{idx}$"
        except ValueError:
            return name
    if name.startswith("absorber_") and ("_T_group" in name or name.endswith("_T")):
        return f"log₁₀ {name.replace('absorber_', '').replace('_', ' ')}"
    if "_v" == name[-2:]:
        return f"v$_{{{name[9:-2]}}}$ [km/s]"
    if "_b" in name:
        return name.replace("absorber_", "").replace("_", " ") + " [km/s]"
    return name


def plot_nuts_diagnostics(
    nuts_result: "NUTSResult",
    *,
    save_path: str | None = None,
    max_params_in_trace: int = 12,
) -> plt.Figure:
    """Convergence + acceptance + walker-movement diagnostics figure.

    Layout (4 panels):
      1. R-hat bar chart (dashed line at 1.01)
      2. ESS-bulk bar chart (log y; dashed line at 400)
      3. Sampler stats text panel (accept rate, divergences, step size, tree depth)
      4. Trace plots — one mini-axes per parameter (up to ``max_params_in_trace``),
         each chain a separate line vs. iteration

    Parameters
    ----------
    nuts_result : NUTSResult
    save_path : str, optional
    max_params_in_trace : int, default 12
        Cap on number of parameters included in the trace grid (the most-varying
        ones by raw-space σ are picked).
    """
    rhat = nuts_result.diagnostics.get("r_hat", {})
    ess = nuts_result.diagnostics.get("ess_bulk", {})
    names = list(nuts_result.free_param_names)
    rhat_vals = np.array([rhat.get(n, np.nan) for n in names])
    ess_vals = np.array([ess.get(n, np.nan) for n in names])

    # Pick params for the trace grid by raw-space σ (variability)
    raw_samples = nuts_result.samples_raw  # shape (n_chains, n_samples, n_params)
    sigmas = np.std(raw_samples.reshape(-1, raw_samples.shape[-1]), axis=0)
    order = np.argsort(-sigmas)
    trace_idx = order[:max_params_in_trace]

    # Figure layout: 2 rows x 2 cols, plus a grid for traces below
    n_traces = len(trace_idx)
    trace_cols = 3
    trace_rows = max(1, math.ceil(n_traces / trace_cols))
    fig = plt.figure(figsize=(11, 4 + 1.4 * trace_rows))
    gs = GridSpec(
        nrows=2 + trace_rows,
        ncols=trace_cols,
        height_ratios=[1.6, 1.0] + [1.1] * trace_rows,
        figure=fig,
        hspace=0.5, wspace=0.3,
    )

    # 1) R-hat
    ax_rhat = fig.add_subplot(gs[0, :2])
    xs = np.arange(len(names))
    ax_rhat.bar(xs, rhat_vals, color="steelblue", width=0.7)
    ax_rhat.axhline(1.01, ls="--", color="firebrick", lw=0.8, label="R̂ = 1.01")
    ax_rhat.set_ylabel("R̂", fontsize=10)
    ax_rhat.set_xticks(xs)
    ax_rhat.set_xticklabels(names, rotation=80, fontsize=6)
    ax_rhat.tick_params(axis="y", labelsize=8)
    ax_rhat.set_title("Gelman-Rubin R̂ per parameter", fontsize=10)
    ax_rhat.legend(fontsize=8, loc="upper right")
    # 2) ESS-bulk
    ax_ess = fig.add_subplot(gs[1, :2])
    ax_ess.bar(xs, np.maximum(ess_vals, 1e-3), color="seagreen", width=0.7)
    ax_ess.axhline(400, ls="--", color="firebrick", lw=0.8, label="ESS = 400")
    ax_ess.set_yscale("log")
    ax_ess.set_ylabel("ESS (bulk)", fontsize=10)
    ax_ess.set_xticks(xs)
    ax_ess.set_xticklabels(names, rotation=80, fontsize=6)
    ax_ess.tick_params(axis="y", labelsize=8)
    ax_ess.legend(fontsize=8, loc="lower right")

    # 3) Sampler-stats text panel
    ax_stat = fig.add_subplot(gs[:2, 2])
    ax_stat.axis("off")
    d = nuts_result.diagnostics
    lines = [
        f"chains × samples: {raw_samples.shape[0]} × {raw_samples.shape[1]}",
        f"warmup steps: {d.get('num_warmup', '?')}",
        "",
        f"accept prob:   {d.get('accept_prob', float('nan')):.3f}",
        f"divergences:   {d.get('n_divergences', '?')}",
        f"mean step size: {d.get('step_size', float('nan')):.4f}",
        f"mean tree depth: {d.get('mean_tree_depth', float('nan')):.2f}",
        "",
        f"max R̂:       {np.nanmax(rhat_vals):.3f}",
        f"min ESS bulk: {np.nanmin(ess_vals):.0f}",
        f"min ESS tail: {min(d.get('ess_tail', {n: float('inf') for n in names}).values()):.0f}",
    ]
    ax_stat.text(
        0.02, 0.98, "\n".join(lines), transform=ax_stat.transAxes,
        fontsize=9, family="monospace", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5",
                  edgecolor="black", lw=0.5),
    )

    # 4) Trace plots
    n_chains = raw_samples.shape[0]
    cmap = plt.get_cmap("tab10")
    for k, pidx in enumerate(trace_idx):
        r, c = divmod(k, trace_cols)
        ax_t = fig.add_subplot(gs[2 + r, c])
        for ci in range(n_chains):
            ax_t.plot(raw_samples[ci, :, pidx], color=cmap(ci % 10),
                      lw=0.5, alpha=0.85)
        ax_t.set_title(names[pidx], fontsize=8)
        ax_t.tick_params(labelsize=7)
        if c == 0:
            ax_t.set_ylabel("raw", fontsize=8)
        if r == trace_rows - 1:
            ax_t.set_xlabel("sample", fontsize=8)

    fig.suptitle("NUTS diagnostics", fontsize=12, y=0.995)
    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig
