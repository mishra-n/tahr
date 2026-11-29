"""Tests for tahr.pipeline.AbsorptionPipeline."""

import jax
import jax.numpy as jnp
import numpy as np

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_instrument_lsf,
    build_voigt_absorber,
    piece_from_spectrum,
)


def _spectrum(wave_min=1200.0, wave_max=1230.0, n=2000):
    wave = np.linspace(wave_min, wave_max, n)
    flux = np.ones(n)
    sigma = 0.02 * np.ones(n)
    return Spectrum.from_arrays(wave, flux, sigma)


def test_empty_pipeline_returns_ones():
    pipeline = AbsorptionPipeline(absorbers=(), continuum=None, lsf=IdentityLSF())
    wave = jnp.linspace(1200.0, 1230.0, 100)
    out = pipeline(wave)
    np.testing.assert_allclose(np.asarray(out), 1.0)


def test_absorber_only_pipeline():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())
    wave = jnp.linspace(1212.0, 1220.0, 200)
    flux = pipeline(wave)
    # At line center, flux should be substantially < 1
    center_idx = int(jnp.argmin(jnp.abs(wave - 1215.67)))
    assert float(flux[center_idx]) < 0.5
    # Far from line center, flux ≈ 1
    assert abs(float(flux[0]) - 1.0) < 1e-6


def test_continuum_only_pipeline():
    spec = _spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=1215.67,
        z=0.0,
        velocity_domain_kms=(-200.0, 200.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    pipeline = AbsorptionPipeline(absorbers=(), continuum=ContinuumMosaic(pieces=(piece,)), lsf=IdentityLSF())
    wave = jnp.linspace(1210.0, 1225.0, 500)
    out = pipeline(wave)
    # Inside the continuum piece's domain, flux ≈ 1 (unit init); outside, also 1
    np.testing.assert_allclose(np.asarray(out), 1.0, atol=1e-6)


def test_full_pipeline_combination():
    spec = _spectrum()
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
    )
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=1215.67,
        z=0.0,
        velocity_domain_kms=(-500.0, 500.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-300.0, vmax=300.0)
    lsf = build_instrument_lsf(spec.wave_aa, windows)
    pipeline = AbsorptionPipeline(
        absorbers=(absorber,), continuum=ContinuumMosaic(pieces=(piece,)), lsf=lsf
    )
    out = pipeline(jnp.asarray(spec.wave_aa))
    assert jnp.all(jnp.isfinite(out))
    # Flux below 1 somewhere (absorption), and above some floor (no negative or NaN)
    assert float(out.min()) < 1.0
    assert float(out.min()) > 0.0


def test_pipeline_differentiable():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())
    wave = jnp.linspace(1212.0, 1220.0, 200)

    def loss(p):
        return p(wave).sum()

    g = jax.grad(loss)(pipeline)
    leaves = jax.tree_util.tree_leaves(g)
    for leaf in leaves:
        if hasattr(leaf, "shape") and leaf.dtype.kind == "f":
            assert jnp.all(jnp.isfinite(leaf))


def test_pipeline_jit_matches_eager():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())
    wave = jnp.linspace(1210.0, 1222.0, 200)
    out_eager = pipeline(wave)
    out_jit = jax.jit(lambda p, w: p(w))(pipeline, wave)
    np.testing.assert_allclose(np.asarray(out_eager), np.asarray(out_jit), rtol=1e-10, atol=1e-30)


def test_multiple_absorbers_sum_tau():
    a1 = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 5e13},
        v_initial=-30.0,
    )
    a2 = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 20.0},
        N_initial={"HI": 1e14},
        v_initial=20.0,
    )
    pipeline = AbsorptionPipeline(absorbers=(a1, a2), continuum=None, lsf=IdentityLSF())
    wave = jnp.linspace(1212.0, 1219.0, 300)
    out = pipeline(wave)
    # Two-component absorber should give two minima (or one broader one)
    assert jnp.all(jnp.isfinite(out))
    assert float(out.min()) < 0.5
