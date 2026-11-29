"""Velocity-space quicklook plot for sanity-checking a fit.

A single :func:`quicklook` function that produces one matplotlib figure with one
subplot per line: observed flux + sigma, fitted model, and shaded mask regions.
No corner plots, no posterior bands — those wait for the MCMC pass.
"""

from __future__ import annotations

import logging
from typing import Sequence

import jax.numpy as jnp
import numpy as np

from ._constants import C_KMS
from .atomic import CATALOG
from .pipeline import AbsorptionPipeline
from .spectrum import Spectrum
from .windows import LineWindowSet

__all__ = ["quicklook"]

_log = logging.getLogger(__name__)


def quicklook(
    pipeline: AbsorptionPipeline,
    spectrum: Spectrum,
    windows: LineWindowSet,
    *,
    line_tempnames: Sequence[str] | None = None,
    vrange_kms: float = 300.0,
    save_path: str | None = None,
):
    """Plot one velocity-space subplot per line: data + sigma, model, shaded mask.

    Parameters
    ----------
    pipeline : AbsorptionPipeline
        The model (presumably fitted) to evaluate at the spectrum's wavelength grid.
    spectrum : Spectrum
        Observed flux/sigma.
    windows : LineWindowSet
        The mask windows; their pixels are highlighted on the plot.
    line_tempnames : list of str, optional
        Lines to show. Defaults to the union of every absorber's tempnames.
    vrange_kms : float, default 300
        Half-width (km/s) of the velocity axis around each line center.
    save_path : str, optional
        If given, save the figure (matplotlib infers format from extension).

    Returns
    -------
    matplotlib.figure.Figure
        The figure object (for further customization or testing).
    """
    import matplotlib.pyplot as plt

    if line_tempnames is not None:
        line_tempnames = [CATALOG.canonical(t) for t in line_tempnames]
    else:
        seen = set()
        line_tempnames = []
        for a in pipeline.absorbers:
            for t in (CATALOG.canonical(n, strict=False) for n in a.line_tempnames):
                if t not in seen:
                    seen.add(t)
                    line_tempnames.append(t)
        if not line_tempnames:
            # Fall back to the unique tempnames in the windows
            for w in windows.windows:
                if w.tempname not in seen:
                    seen.add(w.tempname)
                    line_tempnames.append(w.tempname)

    if not line_tempnames:
        raise ValueError("no lines to plot — pipeline has no absorbers and windows is empty")

    # Determine each line's plot center: average of redshifts where it appears in windows,
    # falling back to absorber z if not in windows.
    centers: list[tuple[str, float]] = []  # (tempname, observed_lam_center)
    for t in line_tempnames:
        zs = [w.z for w in windows.windows if w.tempname == t]
        if zs:
            z = np.mean(zs)
        else:
            # use first absorber that has this line
            z = 0.0
            for a in pipeline.absorbers:
                if t in (CATALOG.canonical(n, strict=False) for n in a.line_tempnames):
                    z = float(a.z)
                    break
        lam0 = CATALOG.lookup(t).lam0_aa
        centers.append((t, lam0 * (1.0 + z)))

    # Evaluate pipeline at the spectrum's wavelengths once.
    model_full = np.asarray(pipeline(jnp.asarray(spectrum.wave_aa)))
    pixel_mask = windows.to_pixel_mask(spectrum.wave_aa)

    n = len(centers)
    fig, axes = plt.subplots(n, 1, figsize=(8, 2.5 * n), sharex=False, squeeze=False)
    axes = axes[:, 0]

    for ax, (tempname, lam_obs_c) in zip(axes, centers):
        v_axis = (spectrum.wave_aa / lam_obs_c - 1.0) * C_KMS
        in_window = (np.abs(v_axis) <= vrange_kms)
        if not in_window.any():
            continue

        v = v_axis[in_window]
        flux = spectrum.flux[in_window]
        sigma = spectrum.sigma[in_window]
        model = model_full[in_window]
        mask_here = pixel_mask[in_window]

        ax.errorbar(v, flux, yerr=sigma, fmt=".", ms=2, color="k", alpha=0.4, label="data")
        ax.plot(v, model, "-", color="red", lw=1.5, label="model")
        if mask_here.any():
            ax.fill_between(v, 0, 1.5, where=mask_here, color="C0", alpha=0.1, step="mid")

        ax.set_xlim(-vrange_kms, vrange_kms)
        ax.set_ylim(-0.05, 1.4)
        ax.axhline(0.0, color="gray", lw=0.5, ls=":")
        ax.axhline(1.0, color="gray", lw=0.5, ls=":")
        ax.axvline(0.0, color="gray", lw=0.5, ls=":")
        ax.set_ylabel("flux")
        ax.set_title(f"{tempname}  λ_obs ≈ {lam_obs_c:.2f} Å")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.7)

    axes[-1].set_xlabel("velocity [km/s]")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    return fig
