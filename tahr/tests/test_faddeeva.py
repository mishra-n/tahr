"""The vendored Faddeeva routines: accuracy against SciPy, and identity with ExoJAX 1.1.3."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import wofz

import tahr  # noqa: F401  (enables float64 before the routines are traced)
from tahr._faddeeva import erfcx, rewofz, rewofzs2


def _grid():
    x = np.concatenate([np.linspace(0.0, 13.0, 261), np.linspace(-13.0, -0.05, 60)])
    y = np.array([1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0])
    return np.meshgrid(x, y, indexing="ij")


def test_rewofz_matches_scipy_in_its_domain():
    X, Y = _grid()
    inner = X**2 + Y**2 < 112.0
    got = np.asarray(jax.vmap(rewofz)(jnp.asarray(X[inner]), jnp.asarray(Y[inner])))
    want = wofz(X[inner] + 1j * Y[inner]).real
    assert np.max(np.abs(got - want)) < 2e-6


def test_rewofzs2_matches_scipy_in_the_far_wings():
    x = np.linspace(10.6, 300.0, 400)
    y = np.full_like(x, 1e-3)
    got = np.asarray(rewofzs2(jnp.asarray(x), jnp.asarray(y)))
    want = wofz(x + 1j * y).real
    assert np.max(np.abs(got - want) / np.abs(want)) < 1e-5


def test_erfcx():
    from scipy.special import erfcx as sp_erfcx

    x = np.linspace(-3.0, 30.0, 500)
    assert np.allclose(np.asarray(erfcx(jnp.asarray(x))), sp_erfcx(x), rtol=1e-6, atol=0)


def test_identical_to_exojax_when_available():
    fad = pytest.importorskip("exojax.special.faddeeva")
    if not hasattr(fad, "rewofzs2"):
        pytest.skip("this ExoJAX release has no rewofzs2")
    X, Y = _grid()
    x, y = jnp.asarray(X.ravel()), jnp.asarray(Y.ravel())
    assert np.array_equal(np.asarray(jax.vmap(rewofz)(x, y)), np.asarray(jax.vmap(fad.rewofz)(x, y)))
    assert np.array_equal(np.asarray(rewofzs2(x + 20.0, y)), np.asarray(fad.rewofzs2(x + 20.0, y)))
