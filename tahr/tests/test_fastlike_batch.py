"""The compiled thread-parallel likelihood (tahr.fastlike.batch) against the NumPy twin.

With today's Voigt function the two must agree to rounding, stage by stage; with the tabulated one they are
compared with the exact function. The number of threads must not change a single bit.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")

from tahr.fastlike import NumpyLogPosterior, extended, voigt
from tahr.fastlike.batch import BatchLogPosterior, make_reference
from tahr.fastlike.selfcheck import agreement
from tahr.fastlike.spec import JointFrozenSpec
from tahr.tests.synthetic_spec import synthetic_problem

CASES = {
    "base": {},
    "clamped": dict(bc="clamped", n_int=2),
    "one_knot": dict(n_int=1),
    "frozen_knots": dict(sampled_knots=False),
    "no_interior_knot": dict(sampled_knots=False, n_int=0),
    "unanchored": dict(sampled_knots=False, n_int=4, anchor=False),
    "neighbour_pieces": dict(pieces_per_chunk=3),
    "neighbour_pieces_edge_clamped": dict(pieces_per_chunk=2, pad_mode="edge", bc="clamped", n_int=1),
    "derived_linear_T": dict(kinds=("turb_frac",), derived="linear T"),
    "edge": dict(pad_mode="edge"),
    "offsets": dict(n_offsets=2),
    "offsets_edge": dict(n_offsets=1, pad_mode="edge", bc="clamped"),
    "fixed_continuum": dict(continuum=None),
    "fixed_continuum_edge_offset": dict(continuum=None, pad_mode="edge", n_offsets=1),
    "derived_prior": dict(kinds=("turb_frac",), derived=True),
    "damped": dict(logN=(19.0, 22.0)),
    "cold": dict(b_kms=(0.1, 1.0)),
    "broad": dict(b_kms=(1e3, 5e4)),
}


def _points(spec, y0, rng, n=6):
    """The truth, jittered points, and points all over the prior box."""
    return np.concatenate([y0[None], y0 + 0.3 * rng.standard_normal((n, y0.size)),
                           rng.logistic(size=(n, y0.size))])


@pytest.fixture(scope="module", autouse=True)
def _kernel():
    if not voigt.fused_tau_available():
        pytest.skip("today's numba kernel is unavailable")


@pytest.mark.parametrize("vk", ["numba", "table"])
@pytest.mark.parametrize("case", list(CASES))
def test_matches_reference(case, vk):
    rng = np.random.default_rng(abs(hash_(case)))
    for _ in range(4):
        spec, y0 = synthetic_problem(rng, **CASES[case])
        ref = make_reference(spec, vk)
        fast = BatchLogPosterior(spec, 2, voigt=vk, reference=ref)
        Y = _points(spec, y0, rng)
        lp = fast(Y)
        assert fast.n_fallback == 0 or case == "cold"
        for y, v in zip(Y, lp):
            # within rounding of today's value or, where that is itself uncertain, of the 80-bit one
            a = agreement(ref, y, v, strict=False)
            assert a["ok"], (case, a)


def hash_(s):
    return sum(ord(c) * 31 ** i for i, c in enumerate(s)) % 2 ** 31


def test_neighbouring_pieces_are_coupled_and_every_coupling_matters():
    """The cross terms between continuum pieces exist in this case, and leaving any one out is noticed."""
    spec, y0 = synthetic_problem(np.random.default_rng(12), pieces_per_chunk=3, n_chunks=2, sn=(20, 40))
    ref = NumpyLogPosterior(spec)
    f = BatchLogPosterior(spec, 1, voigt="numba", reference=ref)
    D = f.data[0]
    own = np.repeat(np.arange(len(D.c_blk)), np.diff(D.pair_ptr))
    cross = np.flatnonzero(D.pairs[:, 0] != own)
    assert cross.size >= 2 and np.any(D.env < np.array([b for b in np.repeat(D.pc[:, 3], D.pc[:, 2])]))
    assert agreement(ref, y0, f(y0))["ok"]
    for k in cross:
        pairs = D.pairs.copy()
        pairs[k, 2] = pairs[k, 1]                                      # an empty overlap
        f.data[0] = D._replace(pairs=pairs)
        assert not agreement(ref, y0, f(y0))["ok"], k


@pytest.mark.skipif(not extended.AVAILABLE, reason="long double is not wider than double here")
def test_referee_knows_the_truth():
    """The 80-bit value agrees with both codes to their rounding, and rejects a value that is off by more."""
    rng = np.random.default_rng(15)
    for case in ("base", "clamped", "neighbour_pieces", "edge", "offsets_edge", "fixed_continuum", "unanchored",
                 "derived_prior"):
        spec, y0 = synthetic_problem(rng, **CASES[case])
        ref = make_reference(spec, "numba")
        v = BatchLogPosterior(spec, 1, voigt="numba", reference=ref)(y0)
        tol = agreement(ref, y0, v)["tol"]
        j = extended.referee(ref, y0, v, tol)
        assert j["ok"] and abs(j["today"]) < 1e-5, (case, j)
        off = max(1e-6, 100 * tol, 100 * abs(j["today"]))
        assert not extended.referee(ref, y0, v + off, tol)["ok"]
        assert not agreement(ref, y0, v + off, strict=False)["ok"]
        # the limit itself: twice the largest error of the reference around this point, or tol. Beyond it: refused
        largest = extended.referee(ref, y0, v - j["new"] + 10 * tol, tol)["today_largest"]
        edge = max(2 * largest, tol)
        for far in (1.2 * edge, -1.2 * edge):
            assert not extended.referee(ref, y0, v - j["new"] + far, tol)["ok"], case
        # an error that the reference shares is not accepted on the reference's account
        class Wrong:
            twins = extended._parts(ref)

            def __call__(self, y):
                return ref(y) + off
        assert not extended.referee(Wrong(), y0, v + off, tol)["ok"]


@pytest.mark.skipif(not extended.AVAILABLE, reason="long double is not wider than double here")
def test_referee_takes_out_the_rounding_of_piled_up_knots():
    """Knots against their upper bound: both codes share the rounding of log(bound - knot), which is no error of the
    fast one. It is recognised; an error on top of it, or a wrong Jacobian shared by both codes, is not let through."""
    rng, seen = np.random.default_rng(21), 0
    for _ in range(6):
        spec, y0 = synthetic_problem(rng, sampled_knots=True)
        groups = [np.asarray(g[0]) for g in spec.ordered_groups if len(g[0]) > 1]
        if not groups:
            continue
        ref = make_reference(spec, "numba")
        y = y0.copy()
        y[groups[0][0]] = 24.0                                         # leaves 4e-11 of the interval to the others
        v = float(BatchLogPosterior(spec, 1, voigt="numba", reference=ref)(y))
        tol = agreement(ref, y, v)["tol"]
        j = extended.referee(ref, y, v, tol)
        assert j["ok"] and j["jacobian_ok"], j
        seen = max(seen, abs(j["jacobian"]))
        far = 3 * max(2 * j["today_largest"], tol) + 1e-6
        assert not extended.referee(ref, y, v + far, tol)["ok"]

        class WrongJacobian(type(ref)):
            def _y_to_x_and_logjac(self, y):
                x, lj = super()._y_to_x_and_logjac(y)
                return x, lj + 0.5
        ref.__class__ = WrongJacobian
        assert not extended.referee(ref, y, float(ref(y)), tol)["ok"]
    assert seen > 1e-7


def test_every_stage_matches_reference():
    rng = np.random.default_rng(5)
    for kw in (dict(n_offsets=1), dict(pieces_per_chunk=2), dict(pad_mode="edge", bc="clamped"), dict(sampled_knots=False)):
        spec, y0 = synthetic_problem(rng, **kw)
        ref = NumpyLogPosterior(spec)
        fast = BatchLogPosterior(spec, 1, voigt="numba")
        for y in _points(spec, y0, rng, 3):
            x, _ = ref._y_to_x_and_logjac(y)
            xf, (st,) = fast.stages(y)
            np.testing.assert_allclose(xf, x, rtol=1e-14, atol=1e-13)
            e = ref._absorption(xf)
            assert np.array_equal(st["absorption"], e)                 # the same kernel, the same bits
            np.testing.assert_allclose(st["m0"], ref._m_sel(e * spec.continuum.c0_eval), atol=1e-13)
            M = np.zeros(st["M"].shape)
            M[ref._col_plan.rows] = ref._marginal_columns_restricted(e, xf)
            np.testing.assert_allclose(st["M"], M, atol=1e-11 * max(1.0, np.abs(M).max()))


@pytest.mark.parametrize("vk", ["numba", "table"])
def test_thread_count_changes_nothing(vk):
    rng = np.random.default_rng(6)
    spec, y0 = synthetic_problem(rng, n_offsets=1)
    Y = y0 + 0.5 * rng.standard_normal((37, y0.size))
    one = BatchLogPosterior(spec, 1, voigt=vk)(Y)
    import numba
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("only one thread here: nothing to compare")
    for n in (2, 3, 8):
        f = BatchLogPosterior(spec, n, voigt=vk)
        assert f.n_threads == min(n, numba.config.NUMBA_NUM_THREADS)
        assert np.array_equal(f(Y), one)
        assert np.array_equal(f(Y[::-1])[::-1], one)                   # nor does the order, or used scratch memory
    assert np.array_equal([BatchLogPosterior(spec, 1, voigt=vk)(y) for y in Y[:3]], one[:3])


@pytest.mark.parametrize("continuum", [None, "marginal"])
def test_joint_is_the_sum(continuum):
    rng = np.random.default_rng(7)
    spec, y0 = synthetic_problem(rng, continuum=continuum)
    other = replace(spec, flux_sel=spec.flux_sel + 0.01, inv_var_sel=0.5 * spec.inv_var_sel)
    joint = JointFrozenSpec(specs=(spec, other), n_params=spec.n_params)
    for vk in ("numba", "table"):
        ref = make_reference(joint, vk)
        Y = _points(spec, y0, rng)
        for y, v in zip(Y, BatchLogPosterior(joint, 2, voigt=vk)(Y)):
            assert agreement(ref, y, v)["ok"]


def test_very_cold_line_goes_to_the_reference():
    """Damping above 0.5 is outside the table: those walkers must come from the exact twin, and be counted."""
    rng = np.random.default_rng(8)
    spec, y0 = synthetic_problem(rng, continuum=None, kinds=("frozen",), n_comp=2)
    ab = [replace(a, broadening={"b_kms": 0.01}) for a in spec.absorbers]
    spec = replace(spec, absorbers=tuple(ab))
    f = BatchLogPosterior(spec, 2, voigt="table")
    lp = f(y0[None])
    assert f.n_fallback == 1 and lp[0] == make_reference(spec, "table")(y0)


def test_outside_the_derived_prior_is_dead():
    rng = np.random.default_rng(9)
    spec, y0 = synthetic_problem(rng, kinds=("turb_frac",), derived=True)
    t = replace(spec.derived_broadening[0], T_hi=1e-3)
    spec = replace(spec, derived_broadening=(t,) + spec.derived_broadening[1:])
    assert BatchLogPosterior(spec, 1)(y0) == -np.inf == NumpyLogPosterior(spec)(y0)


def test_two_fits_in_two_python_threads():
    """numba's thread pool aborts the process when entered twice at once; the calls must take turns."""
    from concurrent.futures import ThreadPoolExecutor
    spec, y0 = synthetic_problem(np.random.default_rng(13))
    Y = y0 + 0.2 * np.random.default_rng(0).standard_normal((40, y0.size))
    fs = [BatchLogPosterior(spec, 2, voigt="table") for _ in range(2)]
    want = fs[0](Y)
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(lambda i: fs[i % 2](Y), range(20)):
            assert np.array_equal(r, want)


def test_a_changed_kernel_file_clears_the_cache(tmp_path):
    from tahr.fastlike.batch import _drop_stale_cache
    src, cache = tmp_path / "voigt_table.py", tmp_path / "cache"
    src.write_text("a = 1")
    cache.mkdir()
    old = [cache / f for f in ("batch._run_data-1.py311.nbi", "batch._run_data-1.py311.1.nbc", "voigt_table._core-9.py311.nbi")]
    other = cache / "voigt._erfcx-3.py311.nbi"
    for f in [*old, other]:
        f.write_text("x")
    assert _drop_stale_cache(str(cache), [src]) and other.exists() and not any(f.exists() for f in old)
    old[0].write_text("x")
    assert not _drop_stale_cache(str(cache), [src]) and old[0].exists()          # nothing changed: kept
    src.write_text("a = 2")
    assert _drop_stale_cache(str(cache), [src]) and not old[0].exists()


def test_a_model_whose_old_kernel_failed_is_refused():
    spec, _ = synthetic_problem(np.random.default_rng(14))
    spec = replace(spec, meta={**spec.meta, "fused_tau": False})
    with pytest.raises(NotImplementedError):
        BatchLogPosterior(spec, 1, voigt="numba")


def test_unsupported_models_say_so():
    rng = np.random.default_rng(10)
    spec, _ = synthetic_problem(rng)
    with pytest.raises(NotImplementedError):
        BatchLogPosterior(replace(spec, continuum=replace(spec.continuum, marginal=False)), 1)
    with pytest.raises(NotImplementedError):
        BatchLogPosterior(replace(spec, mode="identity"), 1)
