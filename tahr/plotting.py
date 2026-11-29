"""Plotting utilities beyond the lightweight :func:`tahr.quicklook.quicklook`.

This module provides:

* :func:`plot_ion_panels` — multi-panel velocity-space view of every (line, z)
  in a fit, with main-absorber ions on top and contaminants below.
* :func:`plot_corner` — corner plot of MCMC posterior samples (requires
  :mod:`corner`).
* :func:`plot_mcmc_diagnostics` — R-hat, ESS, trace, and sampler stats from a
  :class:`tahr.MCMCResult`. :func:`plot_nuts_diagnostics` is a deprecated alias.

The plotting functions are intentionally pure-Python (numpy / matplotlib);
JAX-side work is done by the callers.
"""

from __future__ import annotations

import math
import warnings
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
    from .mcmc.result import MCMCResult

__all__ = ["plot_ion_panels", "plot_joint_line_panels", "plot_corner",
           "plot_mcmc_diagnostics", "plot_nuts_diagnostics"]

# Component-overlay colours for plot_ion_panels, chosen to stay distinct from
# the total-model curve (red) and the data (black).
_COMPONENT_COLORS = (
    "tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown",
    "tab:cyan", "tab:olive", "tab:pink", "tab:gray",
)


# ----------------------------------------------------------------------------
# Ion-velocity panels
# ----------------------------------------------------------------------------


def _collect_lines(absorbers, indices, catalog=None):
    """Return a set of (canonical tempname, z) covered by the given absorbers."""
    catalog = CATALOG if catalog is None else catalog
    out = set()
    for idx in indices:
        if not (0 <= idx < len(absorbers)):
            continue
        a = absorbers[idx]
        for tn in a.line_tempnames:
            out.add((catalog.canonical(tn, strict=False), float(a.z)))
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
    shade_excluded: bool = True,
    bin_by: int = 1,
):
    """Draw the data + model + mask shading for one (line, z) panel.

    ``component_specs`` is an optional sequence of ``(label, color, linestyle,
    model)`` tuples; each component model is overplotted as a thin coloured line
    beneath the total model. The linestyle separates the system's own components
    (solid) from blends and interlopers (dashed).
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

    # Everything the likelihood does NOT see, shaded full height: outside the
    # window entirely, or inside an Exclude() cut-out.
    if shade_excluded and not mask_w.all():
        off = (~mask_w).astype(int)
        e_off = np.diff(off, prepend=0, append=0)
        for s_i, e_i in zip(np.where(e_off == 1)[0], np.where(e_off == -1)[0]):
            ax.axvspan(vw[s_i], vw[min(e_i - 1, len(vw) - 1)],
                       color="0.45", alpha=0.20, lw=0, zorder=0.4)

    # Data may be binned for display; the MODEL curves stay on the full grid, so
    # keep vw/fw/sw untouched and draw from separate arrays.
    v_dat, f_dat, s_dat = vw, fw, sw
    if bin_by > 1 and vw.size >= bin_by:
        # Low-S/N arms (FUSE) are unreadable per pixel. Bin the DATA only; the
        # unbinned data stay behind in light grey so nothing is hidden.
        ax.step(vw, fw, where="mid", color="0.78", lw=0.4)
        k = (vw.size // bin_by) * bin_by
        r = lambda a: np.asarray(a)[:k].reshape(-1, bin_by)   # noqa: E731
        fw_b = np.where(np.isfinite(sw), fw, np.nan)   # masked px must not bias a bin
        sw_b = np.where(np.isfinite(sw), sw, np.nan)
        with np.errstate(invalid="ignore"):
            v_dat = np.nanmean(r(vw), axis=1)
            f_dat = np.nanmean(r(fw_b), axis=1)
            n_ok = np.maximum(np.sum(np.isfinite(r(sw_b)), axis=1), 1)
            s_dat = np.sqrt(np.nansum(r(sw_b) ** 2, axis=1)) / n_ok
    ax.fill_between(v_dat, f_dat - s_dat, f_dat + s_dat, step="mid",
                    color="gray", alpha=0.3, edgecolor="none")
    ax.step(v_dat, f_dat, where="mid", color="black", lw=0.7, alpha=0.95)
    # Data-quality mask: a non-finite sigma is how a pixel is excluded from the fit
    # while being kept in the spectrum (least_squares_fit gives it weight 0). Show
    # them, so a masked pixel is visible rather than silently absent.
    dq = ~np.isfinite(sw)
    if dq.any():
        ax.plot(vw[dq], np.nan_to_num(fw[dq], nan=0.0), linestyle="none",
                marker="x", ms=5, mew=1.4, color="tab:red", zorder=6,
                label="masked (sigma not finite)")
        for vv in vw[dq]:
            ax.axvline(vv, color="tab:red", lw=0.8, alpha=0.35, zorder=0.6)
    # Posterior band, drawn UNDER the model curves: 68% and 95% of the draws.
    if model_draws is not None and len(model_draws):
        dw = np.asarray(model_draws)[:, in_view]
        for lo_q, hi_q, alpha in ((2.5, 97.5, 0.18), (16.0, 84.0, 0.32)):
            ax.fill_between(vw, np.percentile(dw, lo_q, axis=0),
                            np.percentile(dw, hi_q, axis=0),
                            color="tab:purple", alpha=alpha, lw=0, zorder=1.5)
    # Individual absorber contributions (thin), then the total model on top.
    for _label, color, style, comp in component_specs:
        ax.plot(vw, comp[in_view], color=color, lw=0.8, alpha=0.85, ls=style)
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
    component_indices: Sequence[int] | None = None,
    model_draws=None,
    normalize_by=None,
    shade_excluded: bool = True,
    bin_by=None,
    normalize: bool | None = None,
    vrange_kms: float = 300.0,
    cols: int = 3,
    width_per_col: float = 3.6,
    height_per_row: float = 1.7,
    save_path: "str | Sequence[str] | None" = None,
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
        If True, overplot each absorber's *individual* model contribution
        — ``LSF(exp(-τ_i) · continuum)`` — as a thin coloured line on every
        panel, with a figure legend keyed by absorber index and fitted
        velocity. The total model remains the thick red curve.
    component_indices : sequence of int, optional
        Which absorbers to overplot under ``show_components``. Default (None)
        is **every** absorber in the pipeline, blends and interlopers included:
        a panel that draws only the science components leaves the reader unable
        to tell which part of a deep line is the system and which is a
        contaminant, which is exactly the judgement these figures exist to
        support. Absorbers outside ``main_absorber_indices`` are drawn dashed
        and labelled, with their redshift shown when it differs from the
        system's. Pass an explicit sequence to restrict the overlay.
    vrange_kms : float, default 300.0
        Half-width of the velocity x-axis on each panel.
    cols : int, default 3
        Number of columns in each section.
    width_per_col, height_per_row : float
        Per-panel sizing for the figure (in inches).
    bin_by : int or callable, optional
        Bin the plotted DATA by this factor (the model is left at full resolution
        and the unbinned data are drawn behind in light grey). Pass an int to bin
        every panel, or a callable ``observed_wavelength_aa -> int`` to bin only
        some — e.g. ``lambda lam: 5 if lam < 1140 else 1`` to bin a low-S/N FUSE
        arm while leaving COS and MIKE per-pixel.
    shade_excluded : bool, default True
        Shade every in-view pixel the likelihood does NOT see — outside the fit
        window, or inside an ``Exclude()`` cut-out — in full-height grey, so the
        mask is readable directly off the fit figure. The blue bar along the top
        marks the complement (the pixels actually fitted).
    save_path : str, optional
        If given, ``fig.savefig(save_path, dpi=140, bbox_inches="tight")``.
        May also be a sequence of paths -- the figure is rendered once and
        written to each, so ("x.pdf", "x.png") gives both formats.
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

    main_keys = _collect_lines(pipeline.absorbers, main_absorber_indices, catalog)
    main_panels, cont_panels = _section_panels(windows, main_keys)

    # Evaluate model + mask once on the full spectrum.
    wave = np.asarray(spectrum.wave_aa, dtype=np.float64)
    flux = np.asarray(spectrum.flux, dtype=np.float64)
    sigma = np.asarray(spectrum.sigma, dtype=np.float64)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    model = _evaluate_model(pipeline, wave)
    mask = np.asarray(windows.to_pixel_mask(wave), dtype=bool)

    # Optionally evaluate each main absorber's individual model contribution.
    component_specs: list[tuple[str, str, str, np.ndarray]] = []
    if show_components:
        idxs = (list(range(len(pipeline.absorbers))) if component_indices is None
                else list(component_indices))
        main_set = {i for i in main_absorber_indices}
        # The system redshift, for deciding which absorbers need their z spelled out.
        main_z = next((float(pipeline.absorbers[i].z) for i in main_absorber_indices
                       if 0 <= i < len(pipeline.absorbers)), None)
        for j, idx in enumerate(idxs):
            if not (0 <= idx < len(pipeline.absorbers)):
                continue
            absorber = pipeline.absorbers[idx]
            solo = AbsorptionPipeline(
                absorbers=(absorber,), continuum=pipeline.continuum, lsf=pipeline.lsf
            )
            v_i = float(bounded(jnp.asarray(absorber.v_raw),
                                absorber.v_lo, absorber.v_hi))
            z_i = float(absorber.z)
            is_main = idx in main_set
            label = f"abs {idx}  v={v_i:+.0f}"
            if not is_main:
                label += ("  [blend]" if main_z is not None and abs(z_i - main_z) < 1e-6
                          else f"  z={z_i:.4f}")
            component_specs.append((
                label,
                _COMPONENT_COLORS[j % len(_COMPONENT_COLORS)],
                "-" if is_main else "--",
                _evaluate_model(solo, wave),
            ))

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
        component_specs = [(lbl, col, st, m / denom)
                           for lbl, col, st, m in component_specs]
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
                shade_excluded=shade_excluded,
                bin_by=(int(bin_by(lam_rest * (1.0 + float(w.z))))
                        if callable(bin_by) else int(bin_by or 1)),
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
        handles = [Line2D([0], [0], color=col, lw=1.6, ls=st)
                   for _, col, st, _ in component_specs]
        handles.append(Line2D([0], [0], color="tab:red", lw=1.8))
        labels = [lab for lab, _, _, _ in component_specs] + ["total model"]
        # Cap the columns: with every absorber overplotted this legend can carry a
        # dozen entries, and one row of twelve runs off both sides of the figure.
        fig.legend(handles, labels, loc="lower center",
                   bbox_to_anchor=(0.5, 1.0), ncol=min(len(handles), 6),
                   fontsize=8, frameon=False)

    if suptitle:
        fig.suptitle(suptitle, y=0.995, fontsize=12)

    if save_path:
        # One figure, one render, N files: matplotlib picks the writer off each
        # extension, so passing ("x.pdf", "x.png") emits both without replotting.
        for _p in ([save_path] if isinstance(save_path, str) else save_path):
            fig.savefig(_p, dpi=140, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# MCMC corner + diagnostics — implementation lives here, but it imports
# corner / arviz lazily so the rest of the package is usable without them.
# ----------------------------------------------------------------------------


def plot_joint_line_panels(
    pipeline,
    spectra: Sequence[Spectrum],
    windows: Sequence[LineWindowSet],
    *,
    tempnames: Sequence[str],
    z: float,
    datasets: Sequence[str] | None = None,
    bin_by: int = 1,
    vrange_kms: float = 400.0,
    cols: int = 3,
    width_per_col: float = 4.2,
    height_per_row: float = 2.4,
    ylim: tuple[float, float] = (-0.2, 1.5),
    save_path: "str | Sequence[str] | None" = None,
    suptitle: str | None = None,
    catalog=None,
) -> plt.Figure:
    """Overlay every dataset of a :class:`tahr.JointPipeline` under each transition.

    One panel per ``tempname`` at redshift ``z``; inside it, each dataset whose
    fitted pixels reach within ±``vrange_kms`` of the line is drawn in its own colour:
    data (binned by ``bin_by``) and that dataset's model, both divided by the
    dataset's continuum-only model ``LSF(continuum)``. The velocity axis is the
    ABSORBER frame -- each dataset's fitted wavelength offsets are removed -- so
    channels that agree with the shared model line up. Use
    :func:`plot_ion_panels` on ``pipeline.view(k)`` for the full per-dataset
    figure (components, masks, contaminants).
    """
    from .joint import is_joint
    from .waveoffset import apply_wave_offsets

    if not is_joint(pipeline):
        raise TypeError("plot_joint_line_panels needs a JointPipeline")
    catalog = CATALOG if catalog is None else catalog
    labels = list(pipeline.labels)
    use = list(range(len(labels))) if datasets is None else [labels.index(d) for d in datasets]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    evals = {}
    for k in use:
        view = pipeline.view(k)
        wave = np.asarray(spectra[k].wave_aa, np.float64)
        model = _evaluate_model(view, wave)
        if view.continuum is not None:
            cont = _evaluate_model(AbsorptionPipeline(absorbers=(), continuum=view.continuum,
                                                      lsf=view.lsf), wave)
        else:
            cont = np.ones_like(wave)
        wave_abs = np.asarray(apply_wave_offsets(jnp.asarray(wave), view.wave_offsets))
        mask = np.asarray(windows[k].to_pixel_mask(wave), bool)
        evals[k] = (wave_abs, np.asarray(spectra[k].flux, np.float64) / cont, model / cont, mask)

    n = len(tempnames)
    rows = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(rows, min(cols, n), squeeze=False,
                             figsize=(width_per_col * min(cols, n), height_per_row * rows))
    for ax, tn in zip(axes.ravel(), tempnames):
        lam_c = catalog.lookup(tn).lam0_aa * (1.0 + z)
        handles = []
        for j, k in enumerate(use):
            wave_abs, fn, mn, mask = evals[k]
            v = (wave_abs - lam_c) / lam_c * C_KMS
            sel = np.abs(v) <= vrange_kms
            if not (sel & mask).any():
                continue
            col = colors[j % len(colors)]
            vv, ff = v[sel], np.where(mask[sel], fn[sel], np.nan)
            if bin_by > 1:
                nb = len(vv) // bin_by * bin_by
                vv = vv[:nb].reshape(-1, bin_by).mean(1)
                ff = np.nanmean(ff[:nb].reshape(-1, bin_by), 1)
            ax.step(vv, ff, where="mid", color=col, lw=0.8, alpha=0.75)
            ax.plot(v[sel], mn[sel], color=col, lw=1.6)
            handles.append(Line2D([], [], color=col, lw=1.6, label=labels[k]))
        ax.axhline(1.0, color="0.6", lw=0.5, ls=":")
        ax.axhline(0.0, color="0.6", lw=0.5, ls=":")
        ax.axvline(0.0, color="0.6", lw=0.5)
        ax.set_xlim(-vrange_kms, vrange_kms)
        ax.set_ylim(*ylim)
        ax.set_title(f"{tn}  ({catalog.lookup(tn).lam0_aa:.2f} Å)", fontsize=9)
        ax.set_xlabel("v (absorber frame) [km/s]", fontsize=8)
        ax.tick_params(labelsize=7)
        if handles:
            ax.legend(handles=handles, fontsize=7, loc="lower left")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    axes[0][0].set_ylabel("flux / continuum", fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        for p in ([save_path] if isinstance(save_path, str) else list(save_path)):
            fig.savefig(p, dpi=140, bbox_inches="tight")
    return fig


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
            "plot_mcmc_diagnostics requires `arviz`. "
            "Install with `pip install arviz`."
        ) from exc


def _default_corner_params(nuts_result: "MCMCResult") -> list[str]:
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
    nuts_result: "MCMCResult",
    *,
    params: Sequence[str] | None = None,
    physical: bool = True,
    save_path: "str | Sequence[str] | None" = None,
    **corner_kwargs,
) -> plt.Figure:
    """Corner plot of MCMC posterior samples.

    Parameters
    ----------
    nuts_result : MCMCResult
        Output of :func:`tahr.mcmc_fit` (the argument name is historical).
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
        # One figure, one render, N files: matplotlib picks the writer off each
        # extension, so passing ("x.pdf", "x.png") emits both without replotting.
        for _p in ([save_path] if isinstance(save_path, str) else save_path):
            fig.savefig(_p, dpi=140, bbox_inches="tight")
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


def plot_mcmc_diagnostics(
    nuts_result: "MCMCResult",
    *,
    save_path: "str | Sequence[str] | None" = None,
    max_params_in_trace: int = 12,
) -> plt.Figure:
    """Convergence + acceptance + walker-movement diagnostics figure.

    Layout (4 panels):
      1. R-hat bar chart (dashed line at 1.01)
      2. ESS-bulk bar chart (log y; dashed line at 400)
      3. Sampler stats text panel (acceptance fraction, burn-in steps, max R̂, min
         ESS; the divergence / step-size / tree-depth rows are Hamiltonian-sampler
         fields that :func:`tahr.mcmc_fit` fills with sentinels: 0, NaN, NaN)
      4. Trace plots — one mini-axes per parameter (up to ``max_params_in_trace``),
         each chain a separate line vs. iteration

    Parameters
    ----------
    nuts_result : MCMCResult
        Output of :func:`tahr.mcmc_fit` (the argument name is historical).
    save_path : str or sequence of str, optional
        File path(s) to save the figure to; one file per path.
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

    fig.suptitle("MCMC diagnostics", fontsize=12, y=0.995)
    if save_path:
        # One figure, one render, N files: matplotlib picks the writer off each
        # extension, so passing ("x.pdf", "x.png") emits both without replotting.
        for _p in ([save_path] if isinstance(save_path, str) else save_path):
            fig.savefig(_p, dpi=140, bbox_inches="tight")
    return fig


def plot_nuts_diagnostics(*args, **kwargs) -> plt.Figure:
    """Deprecated alias of :func:`plot_mcmc_diagnostics`.

    .. deprecated::
        tahr samples with emcee, not NUTS; call :func:`plot_mcmc_diagnostics`.
        This alias emits a :class:`DeprecationWarning` and will be removed in a
        future release.
    """
    warnings.warn(
        "plot_nuts_diagnostics is deprecated; use plot_mcmc_diagnostics",
        DeprecationWarning, stacklevel=2,
    )
    return plot_mcmc_diagnostics(*args, **kwargs)
