"""End-to-end demo of the tahr MCMC layer (emcee).

Builds two blended LyA absorbers, generates noisy synthetic data (no instrument
LSF), warm-starts with a Levenberg-Marquardt fit, then samples the posterior with
emcee — demonstrating per-parameter priors, a velocity-ordering constraint, and
the corner / diagnostics plots.

    python examples/mcmc_synthetic_lya.py
"""

from __future__ import annotations

import os

import jax.numpy as jnp
import numpy as np

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    LineWindow,
    LineWindowSet,
    ParamPrior,
    PriorSpec,
    Spectrum,
    VelocityOrder,
    build_voigt_absorber,
    least_squares_fit,
    mcmc_fit,
    physical_samples_summary,
    plot_corner,
    plot_mcmc_diagnostics,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def _absorber(logN, v, T, b):
    return build_voigt_absorber(
        line_tempnames=["LyA"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b},
        N_initial={"HI": 10.0 ** logN}, v_initial=v,
        bounds={"N_HI": (1e12, 1e18), "v": (-200.0, 200.0), "T": (1e3, 1e6), "b_other": (1.0, 80.0)},
    )


def main():
    """Fit two blended components with LM, sample with emcee, print and plot the posterior."""
    rng = np.random.default_rng(2026)
    wave = np.linspace(1208.0, 1224.0, 1000)

    # truth: two well-separated components (v_0 < v_1)
    truth = AbsorptionPipeline(
        absorbers=(_absorber(14.3, -45.0, 2.0e4, 12.0), _absorber(14.0, 45.0, 1.6e4, 9.0)),
        continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    windows = LineWindowSet(windows=(LineWindow("LyA", 0.0, ((-400.0, 400.0),), "main"),))

    # warm-start with LM (off-truth init)
    init = AbsorptionPipeline(
        absorbers=(_absorber(14.0, -38.0, 2.5e4, 13.0), _absorber(14.0, 38.0, 2.5e4, 13.0)),
        continuum=None, lsf=IdentityLSF())
    fit = least_squares_fit(init, spectrum, windows, max_steps=200)
    print(f"LM: converged={fit.converged} reason={fit.termination_reason}")

    # MCMC: Jeffreys priors on N (default), tighten v window, order the two velocities
    result = mcmc_fit(
        fit.pipeline, spectrum, windows,
        priors=PriorSpec(by_kind={"v": ParamPrior(bounds=(-120.0, 120.0))}),
        ordering=[VelocityOrder([0, 1])],     # v_0 < v_1
        n_walkers=48, n_steps=2000, burn=500, seed=0, progress=True,
    )

    print(f"\nemcee: {result.n_walkers} walkers x {result.n_steps} steps "
          f"(burn {result.burn}), accept={result.diagnostics['accept_prob']:.2f}, "
          f"max R-hat={result.diagnostics['max_rhat']:.2f}, "
          f"min ESS={result.diagnostics['min_ess_bulk']:.0f}, wall={result.wall_s:.1f}s")
    for name, s in physical_samples_summary(result).items():
        axis = "log10" if s["is_log"] else "lin"
        print(f"  {name:22s} = {s['median']:+8.3f}  [{s['q16']:+.3f}, {s['q84']:+.3f}] ({axis})")

    plot_corner(result, save_path=os.path.join(HERE, "mcmc_synthetic_corner.png"))
    plot_mcmc_diagnostics(result, save_path=os.path.join(HERE, "mcmc_synthetic_diagnostics.png"))
    print("\nSaved mcmc_synthetic_corner.png and mcmc_synthetic_diagnostics.png")


if __name__ == "__main__":
    main()
