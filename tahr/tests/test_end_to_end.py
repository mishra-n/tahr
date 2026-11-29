"""End-to-end integration test (spec §10).

Synthetic two-absorber HI fit at z=0.5 with a mild continuum slope and a COS LP4
LSF. The test is the green-light gate for the substrate: if it passes, the
forward model + fit infrastructure are coherent enough to drive an MCMC layer.
"""

import time

import jax.numpy as jnp
import numpy as np

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    LineWindowSet,
    Spectrum,
    build_instrument_lsf,
    build_voigt_absorber,
    least_squares_fit,
    physical_summary,
    piece_from_spectrum,
)


def _generate_synthetic_spectrum(seed=42):
    """Two HI absorbers (z=0.5, slightly different v's) + mild continuum + COS LP4 LSF."""
    z = 0.5

    abs1 = build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e14},
        v_initial=-30.0,
    )
    abs2 = build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 20.0},
        N_initial={"HI": 5e13},
        v_initial=20.0,
    )

    # Wavelength grid covering both HI_1215 (z=0.5 → 1823 Å) and HI_1025 (z=0.5 → 1538.6 Å)
    wave = np.linspace(1500.0, 1850.0, 6000)
    sigma = 0.02 * np.ones_like(wave)

    # Continuum: mild slope across HI_1215 at z=0.5 (observed center ≈ 1823 Å)
    cont_signal = 1.0 + 0.02 * (wave - 1675.0) / 100.0
    # Add a small bump near HI_1215
    cont_signal += 0.01 * np.exp(-((wave - 1823.0) / 200.0) ** 2)

    # Generate model
    truth_pipeline = AbsorptionPipeline(
        absorbers=(abs1, abs2),
        continuum=None,
        lsf=build_instrument_lsf(
            wave,
            LineWindowSet.uniform(tempnames=["HI_1215", "HI_1025"], z=z, vmin=-500.0, vmax=500.0),
            cos_lifetime_position=4,
        ),
    )
    truth_model = np.asarray(truth_pipeline(jnp.asarray(wave))) * cont_signal

    rng = np.random.default_rng(seed)
    flux = truth_model + rng.normal(0.0, sigma, len(wave))

    return Spectrum.from_arrays(wave, flux, sigma), z


def test_end_to_end_two_component_lya_lyb_fit():
    spectrum, z = _generate_synthetic_spectrum()

    # Build the fit model with reasonable initial guesses (within 1 dex of N, 50% of b, ±10 km/s of v)
    init_abs1 = build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 12.0},
        N_initial={"HI": 5e13},  # truth: 1e14
        v_initial=-25.0,         # truth: -30
        bounds={
            "N_HI": (1e11, 1e16),
            "v": (-150.0, 150.0),
            "b_other": (2.0, 100.0),
            "T": (100.0, 1e7),
        },
    )
    init_abs2 = build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 8e13},  # truth: 5e13
        v_initial=15.0,          # truth: 20
        bounds={
            "N_HI": (1e11, 1e16),
            "v": (-150.0, 150.0),
            "b_other": (2.0, 100.0),
            "T": (100.0, 1e7),
        },
    )

    # Continuum piece around HI_1215. Domain matches the fit-mask extent so the cubic
    # spline knots are all anchored by data. Fit mask is widened to include
    # continuum pixels in the line wings — those pin down the continuum and prevent
    # the N/continuum degeneracy from biasing toward a low-continuum local minimum.
    cont_piece = piece_from_spectrum(
        spectrum,
        rest_wavelength_aa=1215.67,
        z=z,
        velocity_domain_kms=(-600.0, 600.0),
        n_interior_knots=3,
        coef_bounds=(0.85, 1.15),
        anchor_edges=True,
        init="local_upper",
    )
    windows = LineWindowSet.uniform(tempnames=["HI_1215", "HI_1025"], z=z, vmin=-600.0, vmax=600.0)
    lsf = build_instrument_lsf(spectrum.wave_aa, windows, cos_lifetime_position=4)
    pipeline = AbsorptionPipeline(
        absorbers=(init_abs1, init_abs2),
        continuum=ContinuumMosaic(pieces=(cont_piece,)),
        lsf=lsf,
    )

    t0 = time.time()
    result = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    elapsed = time.time() - t0

    summary = physical_summary(result)
    n0 = summary.get("absorber_0_N_HI", {})
    n1 = summary.get("absorber_1_N_HI", {})
    v0 = summary.get("absorber_0_v", {})
    v1 = summary.get("absorber_1_v", {})

    # Recovered N within a factor of 3 of truth (very loose: this is a noisy LM optimum,
    # not a posterior median, and partial degeneracies between components & continuum exist).
    # Adjust if the regime tightens after MCMC.
    if n0.get("value") and n1.get("value"):
        # Take the larger N as "absorber 1" (could be either index due to label degeneracy)
        ns = sorted([n0["value"], n1["value"]], reverse=True)
        # Truth: larger=1e14, smaller=5e13
        assert ns[0] > 3e13 and ns[0] < 5e14
        assert ns[1] > 1e13 and ns[1] < 2e14

    # Velocities (also subject to label permutation, so check both possibilities)
    if v0.get("value") and v1.get("value"):
        vs = sorted([v0["value"], v1["value"]])
        # Truth: -30 and +20
        assert vs[0] < 0 and vs[0] > -100
        assert vs[1] > 0 and vs[1] < 100

    print(f"\n[end-to-end] elapsed={elapsed:.2f} s  converged={result.converged}  n_steps={result.n_steps}")
    for k, v in summary.items():
        print(f"   {k:30s} = {v['value']:.4g} ± {v['sigma']:.4g}")
