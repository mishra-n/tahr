"""The controller's chain conversions compile ONCE per run, not once per window.

Regression for the 2026-10-24 J2339 DLA abort (exit 134 after 78 windows,
``LLVM ERROR: Unable to allocate section memory``): every window converted the
growing post-burn chain with a fresh ``jax.vmap`` / ``jax.jit``, so each window
compiled ~27 new XLA executables (2-absorber test problem). Their LLVM code mappings piled
up until ``vm.max_map_count`` ran out. See [private notes]
"""

from __future__ import annotations

import contextlib

import jax
import jax.monitoring as jm
import jax.numpy as jnp
import numpy as np
import pytest

emcee = pytest.importorskip("emcee")
pytest.importorskip("arviz")

from tahr import ConvergenceConfig, least_squares_fit, mcmc_fit  # noqa: E402
from tahr.mcmc.api import _auto_velocity_ordering  # noqa: E402
from tahr.mcmc.axis import axis_to_raw  # noqa: E402
from tahr.mcmc.problem import build_problem  # noqa: E402
from tahr.mcmc.rowmap import RowMap  # noqa: E402
from tahr.tests.test_mcmc import _two_absorbers  # noqa: E402

_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"


@contextlib.contextmanager
def _count_compiles():
    """Count XLA backend compilations (jit programs AND eager per-primitive ones)."""
    box = {"n": 0}

    def listener(event, duration, **kw):
        if event == _COMPILE_EVENT:
            box["n"] += 1

    jm.register_event_duration_secs_listener(listener)
    try:
        yield box
    finally:
        jm.unregister_event_duration_listener(listener)


@pytest.fixture(scope="module")
def fitted():
    pipe, spec, win = _two_absorbers(-30., 30., 13.8, 13.6)
    res = least_squares_fit(pipe, spec, win, max_steps=100)
    return res.pipeline, spec, win


@pytest.fixture(scope="module")
def problem(fitted):
    pipe, spec, win = fitted
    # the auto velocity ordering puts an ordered lax.scan group into y_to_x_full: the
    # piece whose fresh closure made even a fixed-shape EAGER vmap recompile every call
    p = build_problem(pipe, spec, win, ordering=_auto_velocity_ordering(pipe))
    assert p.ordered_groups
    return p


def _raw_fn(p):
    lo = jnp.asarray(p.extras["pipe_lo"])
    hi = jnp.asarray(p.extras["pipe_hi"])
    al = jnp.asarray(p.axis_log)
    return lambda x: axis_to_raw(x, lo, hi, al)


def _y_rows(n, m, seed=0):
    y = np.random.default_rng(seed).normal(0.0, 2.0, (m, n))
    y[:20] *= 20.0                       # saturated sigmoids: x on the box edges
    return y


@pytest.mark.parametrize("chunk", [7, 64, 4096])
def test_chunked_conversion_is_bit_identical_to_the_old_one(problem, chunk):
    n = problem.n_params
    y = _y_rows(n, 1237)                 # not a multiple of any chunk: the last one is padded
    raw = _raw_fn(problem)
    # old checkpoint / final-result path: un-jitted jax.vmap over the whole chain
    old_x = np.asarray(jax.vmap(problem.y_to_x_full)(jnp.asarray(y)))
    old_r = np.asarray(jax.vmap(raw)(jnp.asarray(old_x)))
    # old merged-chain path: jax.jit(jax.vmap(...)) over the whole chain
    old_xj = np.asarray(jax.jit(jax.vmap(problem.y_to_x_full))(jnp.asarray(y)))

    new_x = RowMap(problem.y_to_x_full, n, mode="eager", chunk=chunk)(y)
    new_r = RowMap(raw, n, mode="eager", chunk=chunk)(new_x)
    new_xj = RowMap(problem.y_to_x_full, n, mode="jit", chunk=chunk)(y)

    for old, new in ((old_x, new_x), (old_r, new_r), (old_xj, new_xj)):
        assert new.shape == old.shape and new.dtype == old.dtype
        np.testing.assert_array_equal(new, old)      # bit for bit, not allclose


def test_rowmap_edge_cases(problem):
    n = problem.n_params
    rm = RowMap(problem.y_to_x_full, n, chunk=16)
    assert rm(np.empty((0, n))).shape == (0, n)
    with pytest.raises(ValueError, match="rows of shape"):
        rm(np.zeros((3, n + 1)))
    with pytest.raises(ValueError, match="mode"):
        RowMap(problem.y_to_x_full, n, mode="pmap")


def test_rowmap_compiles_once_for_any_number_of_rows(problem):
    n = problem.n_params
    raw = _raw_fn(problem)
    lengths = [100, 101, 333, 1000, 2500, 5000]
    # control: the old per-call pattern DOES compile for every new shape (so the counter
    # works and a zero below is not vacuous)
    with _count_compiles() as old:
        for m in lengths:
            jax.vmap(problem.y_to_x_full)(jnp.asarray(_y_rows(n, m))).block_until_ready()
    assert old["n"] >= len(lengths)

    maps = [RowMap(problem.y_to_x_full, n, mode="eager", chunk=512),
            RowMap(problem.y_to_x_full, n, mode="jit", chunk=512),
            RowMap(raw, n, mode="eager", chunk=512)]
    for rm in maps:
        rm(_y_rows(n, 10))                                   # first call compiles
    with _count_compiles() as new:
        for m in lengths:
            for rm in maps:
                rm(_y_rows(n, m))
    assert new["n"] == 0


def _controller_case(name, fitted):
    """(pipeline, spectrum, windows, mcmc_fit kwargs) for one controller configuration."""
    if name == "pool_marginal_continuum":
        # the production shape (J2339): fork pool, continuum coefficients marginalized,
        # knot POSITIONS sampled, an LSF with chunks, a velocity-ordered pair
        from tahr import ContinuumPrior
        from tahr.mcmc.ordering import VelocityOrder
        from tahr.tests.test_fastlike import _parity_case

        _, pipe, spec, win = _parity_case("chunked_marg_constant")
        return pipe, spec, win, dict(
            backend="pool", n_processes=2, ordering=[VelocityOrder([0, 1])],
            marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.08),
            sample_continuum_loc=True, continuum_draws=20)
    pipe, spec, win = fitted
    return pipe, spec, win, (dict(backend="pool", n_processes=2) if name == "pool"
                             else dict(backend="jax"))


@pytest.mark.parametrize("case", ["jax", "pool", "pool_marginal_continuum"])
def test_controller_compiles_do_not_grow_with_windows(fitted, case):
    """n_steps='auto' with a checkpoint_fn AND a convergence prefix (so both per-window
    conversions run): after the second window, no window compiles anything."""
    pipe, spec, win, kw = _controller_case(case, fitted)
    first_kw = {k: v for k, v in kw.items() if k not in ("backend", "n_processes")}
    first = mcmc_fit(pipe, spec, win, n_walkers=24, n_steps=60, burn=20, seed=1,
                     backend="jax", progress=False, **first_kw)
    prefix = {k: np.asarray(v) for k, v in first.samples_physical.items()}
    counts, post_len = [], []
    # unreachable targets: the controller runs every window to the budget
    cfg = ConvergenceConfig(window=20, rhat_target=1.0001, ess_target=1e9,
                            max_steps=240, thin_by=1)
    with _count_compiles() as box:
        def ckpt(samples_physical, samples_raw, final_y, names, entry):
            counts.append(box["n"])
            post_len.append(int(entry["stored_steps"]) - int(entry["burn_stored"]))
            assert samples_raw.shape[1] == post_len[-1]

        mc = mcmc_fit(pipe, spec, win, n_walkers=24, n_steps="auto", convergence=cfg,
                      seed=0, progress=False, checkpoint_fn=ckpt,
                      convergence_prefix=prefix, init_y=first.final_y,
                      init_y_names=first.free_param_names, **kw)
        after_final = box["n"]
    hist = mc.diagnostics["controller"]["history"]
    assert len(counts) == len(hist) == 12
    assert all("merged" in h for h in hist)                  # the merged check ran each window
    assert len(set(post_len)) >= 8                           # the chain really changed shape
    if kw["backend"] == "pool":
        assert mc.diagnostics["backend"].startswith("fastlike-pool")
    # window 1's checkpoint compiles the eager conversions and its merged check compiles
    # the jitted one (counted at window 2); from then on nothing may compile
    growth = np.diff(counts)[1:]
    assert np.all(growth == 0), f"per-window compiles {np.diff(counts).tolist()}"
    # the final conversion reuses the same programs (continuum draws, when on, compile
    # their own conditional-posterior program once, after the chain)
    if not kw.get("marginalize_continuum"):
        assert after_final == counts[-1]
