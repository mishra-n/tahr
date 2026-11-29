"""Evidence-mode (nested_fit) tests: cross-checked logZ on a small problem,
ordering correction bookkeeping, and the measured-collapse warning."""

from __future__ import annotations

import math
import warnings as _warnings

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("nautilus")
pytest.importorskip("dynesty")

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
)
from tahr.mcmc import nested_fit
from tahr.mcmc.nested import COLLAPSE_WARN_DIM, LOGZ_XCHECK_TOL

_BOUNDS = {"N_HI": (1e12, 1e16), "v": (-150.0, 150.0), "b_ref": (2.0, 50.0)}


def _mk(logN, v, freeze=("v",)):
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 14.0,
                         "f_turb_initial": 0.7},
        N_initial={"HI": 10.0 ** logN}, v_initial=v, bounds=_BOUNDS,
        freeze=freeze)


def _problem(n_absorbers=1):
    rng = np.random.default_rng(4)
    wave = np.linspace(1212.0, 1219.0, 500)
    vs = np.linspace(-40.0, 40.0, n_absorbers)
    truth = AbsorptionPipeline(
        absorbers=tuple(_mk(13.7, v, freeze=()) for v in vs),
        continuum=None, lsf=IdentityLSF())
    sigma = np.full_like(wave, 0.02)
    flux = np.asarray(truth(jnp.asarray(wave))) + rng.normal(0, sigma)
    spectrum = Spectrum.from_arrays(wave, flux, sigma)
    windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-350.0, vmax=350.0)
    return truth, spectrum, windows


def test_nested_fit_crosschecked_logz():
    pipe, spectrum, windows = _problem(1)
    res = nested_fit(pipe, spectrum, windows, nlive=200, cross_check=True, seed=1)
    assert np.isfinite(res.logz)
    assert res.logz_crosscheck is not None
    assert abs(res.logz - res.logz_crosscheck) <= LOGZ_XCHECK_TOL + 0.5
    assert res.n_sampled == 4                      # N, v, b_ref, f_turb
    assert res.logz_ordering_correction == 0.0     # single absorber: no groups
    assert set(res.samples_x) == {"absorber_0_N_HI", "absorber_0_v",
                                  "absorber_0_b_ref", "absorber_0_f_turb"}
    # posterior sanity: recovered N within the box, near truth
    logN = np.log10(10.0 ** res.samples_x["absorber_0_N_HI"]) \
        if res.samples_x["absorber_0_N_HI"].max() > 20 else res.samples_x["absorber_0_N_HI"]
    assert 13.0 < np.median(logN) < 14.4


def test_nested_fit_ordering_correction_and_warning():
    pipe, spectrum, windows = _problem(2)          # auto VelocityOrder group of 2
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        res = nested_fit(pipe, spectrum, windows, nlive=100, cross_check=False,
                         seed=2)
    assert res.n_sampled == 8
    assert res.logz_ordering_correction == pytest.approx(math.lgamma(3))  # log 2!

    # >= COLLAPSE_WARN_DIM sampled params must warn (5 absorbers x 4 = 20).
    # The warning is emitted before sampling starts, and a 20-D nested run is
    # exactly the regime measured as unlearnable — so cap the likelihood budget
    # hard rather than letting the sampler run (unbounded, it never returns).
    pipe5, spec5, win5 = _problem(5)
    with pytest.warns(UserWarning, match="COLLAPSE"):
        nested_fit(pipe5, spec5, win5, nlive=50, cross_check=False, seed=3,
                   maxcall=2000)
    assert COLLAPSE_WARN_DIM == 20
