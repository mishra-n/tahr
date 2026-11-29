"""mcmc_fit is reproducible from `seed`; clipped prior bounds raise a warning."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("emcee")
pytest.importorskip("arviz")

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    LineWindowSet,
    ParamPrior,
    PriorSpec,
    Spectrum,
    build_voigt_absorber,
    mcmc_fit,
)

_BOUNDS = {"N_HI": (1e12, 1e18), "v": (-200.0, 200.0), "T": (1e3, 1e6), "b_other": (1.0, 80.0)}


def _problem():
    def mk(logN, v):
        return build_voigt_absorber(
            line_tempnames=["LyA"], z=0.0,
            broadening_spec={"kind": "thermal", "T_initial": 1.5e4, "b_other_initial": 10.0},
            N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_BOUNDS)

    rng = np.random.default_rng(3)
    wave = np.linspace(1210, 1220, 600)
    truth = AbsorptionPipeline(absorbers=(mk(14.5, -10.0),), continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.03)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma)
    init = AbsorptionPipeline(absorbers=(mk(14.3, 0.0),), continuum=None, lsf=IdentityLSF())
    windows = LineWindowSet.uniform(tempnames=["LyA"], z=0.0, vmin=-300.0, vmax=300.0)
    return init, Spectrum.from_arrays(wave, flux, sigma), windows


def test_same_seed_same_chain_regardless_of_global_state():
    init, spectrum, windows = _problem()
    kw = dict(n_walkers=12, n_steps=40, burn=10, seed=5, progress=False, ordering=None)
    np.random.seed(1)
    a = mcmc_fit(init, spectrum, windows, **kw)
    np.random.seed(2)          # a different global state must not change the chain
    b = mcmc_fit(init, spectrum, windows, **kw)
    c = mcmc_fit(init, spectrum, windows, **{**kw, "seed": 6})
    assert np.array_equal(a.samples_raw, b.samples_raw)
    assert not np.array_equal(a.samples_raw, c.samples_raw)


def test_clipped_prior_bounds_warn():
    init, spectrum, windows = _problem()
    wide = PriorSpec(by_kind={"v": ParamPrior(scale="linear", bounds=(-500.0, 500.0))})
    with pytest.warns(UserWarning, match="extend past the model's hard bounds"):
        mcmc_fit(init, spectrum, windows, priors=wide, n_walkers=12, n_steps=5, burn=0,
                 seed=0, progress=False, ordering=None)
