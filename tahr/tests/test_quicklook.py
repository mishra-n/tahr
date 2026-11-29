"""Tests for tahr.quicklook.quicklook."""

import os

import matplotlib

matplotlib.use("Agg")  # headless backend for CI/test

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tahr import (  # noqa: E402
    AbsorptionPipeline,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    quicklook,
)


def _basic_setup():
    wave = np.linspace(1210.0, 1222.0, 1000)
    flux = np.ones_like(wave)
    sigma = 0.02 * np.ones_like(wave)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e14},
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    return pipeline, spectrum, windows


def test_quicklook_returns_figure():
    pipeline, spectrum, windows = _basic_setup()
    fig = quicklook(pipeline, spectrum, windows)
    # Should have one Axes
    assert len(fig.axes) == 1


def test_quicklook_saves_file(tmp_path):
    pipeline, spectrum, windows = _basic_setup()
    path = tmp_path / "quicklook.pdf"
    fig = quicklook(pipeline, spectrum, windows, save_path=str(path))
    assert path.exists()
    assert path.stat().st_size > 100  # non-empty


def test_quicklook_with_explicit_tempnames(tmp_path):
    pipeline, spectrum, windows = _basic_setup()
    fig = quicklook(pipeline, spectrum, windows, line_tempnames=["HI_1215"])
    assert len(fig.axes) == 1


def test_quicklook_multiple_lines():
    # Two absorbers, two lines
    wave = np.linspace(1200.0, 1230.0, 2000)
    flux = np.ones_like(wave)
    sigma = 0.02 * np.ones_like(wave)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    a1 = build_voigt_absorber(
        ["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e14},
    )
    # HI_1025 at 1025.7 Å × (1+0.18) ≈ 1210.3 Å — also in the wave range
    a2 = build_voigt_absorber(
        ["HI_1025"],
        z=0.18,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e15},
    )
    pipeline = AbsorptionPipeline(absorbers=(a1, a2), continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    windows = windows.add_window("HI_1025", 0.18, [(-300.0, 300.0)])
    fig = quicklook(pipeline, spectrum, windows)
    assert len(fig.axes) == 2
