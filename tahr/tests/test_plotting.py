"""Smoke tests for the plotting module."""

from __future__ import annotations

import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import jax.numpy as jnp
import numpy as np
import pytest

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    LineWindow,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    plot_ion_panels,
)


def _make_two_absorber_spectrum():
    rng = np.random.default_rng(7)
    wave = np.linspace(1820, 1860, 600)  # observed-frame HI_1215 near z=0.5
    main = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.5,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 14.0},
        N_initial={"HI": 5e14}, v_initial=0.0,
    )
    # A separate "contaminant" — HI_1215 at a different z, falling in the same window
    cont = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.51,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 14.0},
        N_initial={"HI": 1e14}, v_initial=0.0,
    )
    pipe = AbsorptionPipeline(absorbers=(main, cont), continuum=None, lsf=IdentityLSF())
    flux_clean = np.asarray(pipe(jnp.asarray(wave)))
    sigma = np.full_like(wave, 0.02)
    flux = flux_clean + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    return pipe, spectrum


def test_plot_ion_panels_main_only():
    pipe, spectrum = _make_two_absorber_spectrum()
    windows = LineWindowSet(windows=(
        LineWindow("HI_1215", 0.5, ((-300., 300.),), "main"),
    ))
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "panels.png")
        fig = plot_ion_panels(pipe, spectrum, windows, save_path=out, vrange_kms=300.0)
        assert os.path.exists(out)
        assert os.path.getsize(out) > 1000
        # 1 main panel + 1 header => 2 named axes at minimum, plus the filler ones
        assert len(fig.axes) >= 1


def test_plot_ion_panels_main_and_contaminant():
    pipe, spectrum = _make_two_absorber_spectrum()
    windows = LineWindowSet(windows=(
        LineWindow("HI_1215", 0.5, ((-300., 300.),), "main"),
        LineWindow("HI_1215", 0.51, ((-300., 300.),), "contam"),
    ))
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "panels.png")
        fig = plot_ion_panels(
            pipe, spectrum, windows,
            main_absorber_indices=(0,),
            vrange_kms=300.0,
            save_path=out,
        )
        assert os.path.exists(out)
        # main section + spacer + cont section: more axes than the single-panel case
        # Two header axes, two panel rows, one spacer
        assert len(fig.axes) >= 4


def test_plot_ion_panels_custom_vrange():
    pipe, spectrum = _make_two_absorber_spectrum()
    windows = LineWindowSet(windows=(
        LineWindow("HI_1215", 0.5, ((-500., 500.),), "main"),
    ))
    fig = plot_ion_panels(pipe, spectrum, windows, vrange_kms=500.0)
    # All visible axes should have the x-limits at +/- vrange
    axes_with_xlim = [ax for ax in fig.axes if ax.get_xlim() != (0.0, 1.0)]
    assert axes_with_xlim, "expected at least one panel with data limits"
    for ax in axes_with_xlim:
        xl = ax.get_xlim()
        # Headers/spacers may have lim (0, 1) — skip those
        if xl == (0.0, 1.0):
            continue
        assert pytest.approx(xl[0], abs=1.0) == -500.0
        assert pytest.approx(xl[1], abs=1.0) == 500.0


def test_plot_ion_panels_show_components():
    """show_components overplots each main absorber and adds a keyed legend."""
    pipe, spectrum = _make_two_absorber_spectrum()
    windows = LineWindowSet(windows=(
        LineWindow("HI_1215", 0.5, ((-300., 300.),), "main"),
    ))
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "panels_components.png")
        fig = plot_ion_panels(
            pipe, spectrum, windows,
            main_absorber_indices=(0, 1),
            show_components=True,
            vrange_kms=300.0,
            save_path=out,
        )
        assert os.path.exists(out)
        assert os.path.getsize(out) > 1000
        # show_components adds exactly one figure-level legend
        assert len(fig.legends) == 1
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any("abs 0" in lab for lab in labels)
        assert any("abs 1" in lab for lab in labels)
        assert "total model" in labels


def test_plot_ion_panels_no_components_no_legend():
    """Without show_components there is no figure legend (default behaviour)."""
    pipe, spectrum = _make_two_absorber_spectrum()
    windows = LineWindowSet(windows=(
        LineWindow("HI_1215", 0.5, ((-300., 300.),), "main"),
    ))
    fig = plot_ion_panels(pipe, spectrum, windows, vrange_kms=300.0)
    assert len(fig.legends) == 0


def test_component_colors_distinct_from_total():
    """Component overlay colours must not collide with the red total-model line."""
    from tahr.plotting import _COMPONENT_COLORS

    assert "tab:red" not in _COMPONENT_COLORS
    assert "red" not in _COMPONENT_COLORS
    assert len(_COMPONENT_COLORS) == len(set(_COMPONENT_COLORS))  # all distinct


def test_bin_by_leaves_model_curves_on_the_full_grid():
    """Binning must affect the DATA only.

    Overwriting the velocity axis with the binned one breaks the model curves
    ('x and y must have same first dimension'), so exercise a panel with both
    show_components and a callable bin_by.
    """
    import matplotlib
    matplotlib.use("Agg")

    wave = np.linspace(1210.0, 1222.0, 1200)
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e14}, v_initial=0.0,
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None,
                                  lsf=IdentityLSF())
    flux = np.asarray(pipeline(jnp.asarray(wave)))
    spectrum = Spectrum.from_arrays(wave, flux, 0.05 * np.ones_like(wave))
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)

    for bin_by in (4, lambda lam: 5 if lam < 1300.0 else 1):
        fig = plot_ion_panels(pipeline, spectrum, windows, show_components=True,
                              bin_by=bin_by)
        assert fig is not None
        import matplotlib.pyplot as plt; plt.close(fig)


def test_masked_pixels_are_drawn_not_hidden():
    """sigma=inf marks a pixel excluded from the fit; the panel must flag it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wave = np.linspace(1210.0, 1222.0, 800)
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e14}, v_initial=0.0,
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None,
                                  lsf=IdentityLSF())
    flux = np.asarray(pipeline(jnp.asarray(wave)))
    sigma = 0.05 * np.ones_like(wave)
    sigma[400] = np.inf                     # one masked pixel, mid-line
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)

    for bin_by in (1, 4):
        fig = plot_ion_panels(pipeline, spectrum, windows, bin_by=bin_by)
        # axes[0] is a section header; scan every axis for the marker
        marked = any(ln.get_marker() == "x" for ax in fig.axes for ln in ax.lines)
        assert marked, f"masked pixel not marked (bin_by={bin_by})"
        plt.close(fig)
