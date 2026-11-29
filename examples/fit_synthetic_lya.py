"""Self-contained end-to-end example: fit synthetic LyA absorption.

Builds one absorber under a tilted continuum, adds noise, and recovers it with a
Levenberg-Marquardt fit that also fits the continuum. The data are synthetic, so
the script runs out-of-the-box without any observational FITS files.

Run with ``python examples/fit_synthetic_lya.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    least_squares_fit,
    physical_summary,
    piece_from_spectrum,
    quicklook,
)


def main() -> None:
    """Build the synthetic spectrum, fit it, print the summary and save a quicklook plot."""
    rng = np.random.default_rng(0)

    # 1) Truth model: one LyA absorber at z=0.0 with a mild continuum tilt.
    truth_absorber = build_voigt_absorber(
        line_tempnames=["LyA"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1.5e4, "b_other_initial": 12.0},
        N_initial={"HI": 3e14},
        v_initial=-25.0,
    )
    wave = np.linspace(1208.0, 1224.0, 4000)
    truth_pipeline = AbsorptionPipeline(
        absorbers=(truth_absorber,), continuum=None, lsf=IdentityLSF()
    )
    flux_clean = np.asarray(truth_pipeline(jnp.asarray(wave)))
    # Continuum signal (multiplicative)
    cont_signal = 1.0 + 0.02 * (wave - 1215.0) / 5.0
    flux = flux_clean * cont_signal + rng.normal(0.0, 0.015, len(wave))
    sigma = 0.015 * np.ones_like(wave)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)

    # 2) Build fit model — start from noticeably wrong guesses.
    init_absorber = build_voigt_absorber(
        line_tempnames=["LyA"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
        v_initial=0.0,
        bounds={
            "N_HI": (1e12, 1e18),
            "v": (-150.0, 150.0),
            "b_other": (2.0, 80.0),
            "T": (1e3, 1e6),
        },
    )

    # 3) Continuum piece. Note: the spline domain should be roughly matched to the fit
    # window — a cubic spline whose domain is much wider than the data-constrained
    # region becomes under-determined and the knot values can drift to the bounds.
    cont_piece = piece_from_spectrum(
        spectrum,
        rest_wavelength_aa=1215.67,
        z=0.0,
        velocity_domain_kms=(-500.0, 500.0),
        n_interior_knots=3,
        coef_bounds=(0.9, 1.1),
        anchor_edges=True,
        init="local_median",
    )

    # 4) Windows for the fit loss
    windows = LineWindowSet.uniform(tempnames=["LyA"], z=0.0, vmin=-400.0, vmax=400.0)

    # 5) Assemble pipeline and fit
    pipeline = AbsorptionPipeline(
        absorbers=(init_absorber,),
        continuum=ContinuumMosaic(pieces=(cont_piece,)),
        lsf=IdentityLSF(),
    )

    result = least_squares_fit(pipeline, spectrum, windows, max_steps=200)
    summary = physical_summary(result)

    print(f"Converged: {result.converged}  steps={result.n_steps}")
    print("\nPhysical summary:")
    for k, v in summary.items():
        print(f"  {k:30s} = {v['value']:.4g} ± {v['sigma']:.4g}")

    print("\nTruth values (for comparison):")
    print(f"  N(HI) = 3e14 cm^-2,  v = -25 km/s,  T = 1.5e4 K,  b_other = 12 km/s")

    # 6) Quicklook plot
    out_path = "fit_synthetic_lya_quicklook.pdf"
    quicklook(result.pipeline, spectrum, windows, save_path=out_path)
    print(f"\nQuicklook saved to {out_path}")


if __name__ == "__main__":
    main()
