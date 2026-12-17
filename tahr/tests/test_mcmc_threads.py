"""mcmc_fit(backend="threads"): real pipelines, the same chain as the pool, and the check that runs inside it."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("emcee")
pytest.importorskip("numba")

from tahr.fastlike import voigt
from tahr.fastlike.batch import BatchLogPosterior, make_reference
from tahr.fastlike.selfcheck import LikelihoodMismatch, ThreadBackend, agreement
from tahr.mcmc import mcmc_fit
from tahr.mcmc.backends import freeze_model_spec
from tahr.tests import test_fastlike as TF
from tahr.tests.synthetic_spec import synthetic_problem

if not voigt.fused_tau_available():
    pytest.skip("today's numba kernel is unavailable", allow_module_level=True)

NOT_COVERED = {"identity_thermal_colorder", "identity_marg_locs", "chunked_sampledcont"}
BUILD = {**{c: (lambda c=c: TF._parity_case(c)) for c in TF.CASES},
         "dla": lambda: TF._dla_like_case(3, "constant"), "dla_edge": lambda: TF._dla_like_case(3, "edge"),
         "cgm": lambda: TF._cgm_case(5, "constant"), "offset": lambda: TF._offset_case()}


@pytest.mark.parametrize("case", list(BUILD))
def test_pipelines_match_reference(case):
    prob, pipe, sp, win = BUILD[case]()[:4]
    spec = freeze_model_spec(prob, pipe, sp, win, verify=False)
    if case in NOT_COVERED:
        with pytest.raises(NotImplementedError):
            BatchLogPosterior(spec, 1)
        return
    rng = np.random.default_rng(0)
    y0 = np.asarray(prob.y_init)
    Y = np.concatenate([y0 + 0.3 * rng.standard_normal((6, y0.size)), rng.logistic(size=(6, y0.size))])
    for vk in ("numba", "table"):
        ref = make_reference(spec, vk)
        for y, v in zip(Y, BatchLogPosterior(spec, 2, voigt=vk)(Y)):
            a = agreement(ref, y, v, strict=False)
            assert a["ok"], (vk, a)


def _fit(case, backend, **kw):
    prob, pipe, sp, win = TF._parity_case(case)
    cont = pipe.continuum is not None and case != "chunked_sampledcont"
    return mcmc_fit(pipe, sp, win, backend=backend, n_processes=2, n_walkers=64, n_steps=120, burn=20, seed=3,
                    marginalize_continuum=cont, continuum_draws=0, progress=False, **kw)


@pytest.mark.parametrize("case", ["chunked_marg_constant", "chunked_mixed_kinds"])
def test_same_chain_as_the_pool(monkeypatch, case):
    monkeypatch.setenv("TAHR_FASTLIKE_VOIGT", "numba")
    a, b = _fit(case, "pool"), _fit(case, "threads")
    assert b.diagnostics["backend"].startswith("fastlike-threads(2,voigt=numba)")
    for k, v in a.samples_physical.items():
        assert np.array_equal(v, b.samples_physical[k]), k


def test_self_check_is_recorded():
    r = _fit("chunked_marg_constant", "threads")
    c = r.diagnostics["likelihood_check"]
    assert r.diagnostics["backend"].startswith("fastlike-threads(2,voigt=table)")
    assert c["n_checked"] >= 1 and c["passed"] and c["n_eval"] >= 64 * 120


def test_unsupported_model_uses_the_pool():
    with pytest.warns(UserWarning, match="using the process pool instead"):
        r = _fit("chunked_sampledcont", "threads")
    assert r.diagnostics["backend"].startswith("fastlike-pool")
    assert "likelihood_check" not in r.diagnostics
    assert r.diagnostics["threads_refused"].startswith("NotImplementedError")


def test_a_wrong_likelihood_stops_the_run():
    spec, y0 = synthetic_problem(np.random.default_rng(2))
    b = ThreadBackend(spec, 2, y_check=y0)
    D = b.f.data[0]
    b.f.data[0] = D._replace(ivar=D.ivar * (1 + 1e-9))
    with pytest.raises(LikelihoodMismatch):
        for _ in range(3):
            b(np.repeat(y0[None], 8, axis=0))
            b.check.wait()
        b.close()
    with pytest.raises(LikelihoodMismatch):                          # and it is caught before the run starts
        _broken_backend(spec, y0)


def _broken_backend(spec, y0):
    import tahr.fastlike.selfcheck as S
    real = S.BatchLogPosterior

    class Wrong(real):
        def __call__(self, y):
            return super().__call__(y) + 1e-5
    S.BatchLogPosterior = Wrong
    try:
        ThreadBackend(spec, 1, y_check=y0)
    finally:
        S.BatchLogPosterior = real


def test_a_killed_checking_process_is_noticed_and_replaced():
    spec, y0 = synthetic_problem(np.random.default_rng(5))
    b = ThreadBackend(spec, 2, y_check=y0)
    b.check.max_fraction, b.check.budget = 1.0, 1e9
    b(y0[None])
    b.check.wait()
    assert b.check.n_checked == 1
    for k in range(1, 4):
        b.check._proc.kill()
        b.check._proc.join()
        with pytest.warns(RuntimeWarning, match="NOT checked" if k == 3 else "started again"):
            for _ in range(3):
                b(y0[None])
        if k < 3:
            b.check.wait()
            assert b.check.n_checked == 1 + k                          # it goes on checking
    assert b.report()["n_lost"] == 3
    b(y0[None])                                                        # and the run itself goes on
    b.close()


def test_the_checking_process_ends_when_the_run_is_killed(tmp_path):
    """kill -9 on the run: its checking process must not stay behind."""
    import os
    import signal
    import subprocess
    import sys
    import time
    code = ("import numpy as np, sys, time\n"
            "from tahr.tests.synthetic_spec import synthetic_problem\n"
            "from tahr.fastlike.selfcheck import ThreadBackend\n"
            "s, y = synthetic_problem(np.random.default_rng(1))\n"
            "b = ThreadBackend(s, 1)\n"
            "b(y[None]); b.check.wait()\n"
            "print(b.check._proc.pid, flush=True)\n"
            "time.sleep(600)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    child = int(p.stdout.readline())
    os.kill(child, 0)                                                  # it is there
    p.send_signal(signal.SIGKILL)
    p.wait()
    for _ in range(100):
        try:
            with open(f"/proc/{child}/stat") as fh:                    # a zombie no longer holds anything
                if fh.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return
        except OSError:
            if not os.path.isdir("/proc"):
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    return
            else:
                return
        time.sleep(0.1)
    os.kill(child, signal.SIGKILL)
    pytest.fail("the checking process outlived the run")


def test_an_error_in_the_checking_process_is_not_a_wrong_likelihood(monkeypatch):
    import tahr.fastlike.selfcheck as S

    def no_memory(*a, **k):
        raise MemoryError("x")
    spec, y0 = synthetic_problem(np.random.default_rng(7))
    monkeypatch.setattr(S, "agreement", no_memory)                     # inherited by the forked process
    b = ThreadBackend(spec, 1)
    with pytest.warns(RuntimeWarning, match="failed with MemoryError"):
        b(y0[None])
        b.check.wait()
    assert b.report()["n_lost"] == 1 and b.report()["passed"] is None  # nothing compared: no verdict
    b.check._stop()


def test_a_difference_that_is_never_settled_is_not_a_pass(monkeypatch):
    """The referee is slow and its process is lost: the run goes on, but must not look like a checked one."""
    import tahr.fastlike.selfcheck as S
    real = S.agreement

    def slow_referee(ref, y, lp, *, strict=True):
        if not strict:
            import time
            time.sleep(600)
        return real(ref, y, lp, strict=True)
    spec, y0 = synthetic_problem(np.random.default_rng(7))
    b = ThreadBackend(spec, 1, self_check=False)
    monkeypatch.setattr(S, "agreement", slow_referee)                  # inherited by the forked process
    b.check = S.SelfCheck(spec, b.voigt)
    b.check.offer(y0[None], b.f(y0[None]) + 1e-5, 1.0)
    for _ in range(600):
        b.check.wait(0.1)
        if b.check._unsettled is not None:
            break
    assert b.check._unsettled is not None and b.report()["n_checked"] == 0
    b.check.patience_s = 0.0
    with pytest.warns(RuntimeWarning, match="while settling a difference of 1e-05"):
        b.check.wait(0.0)
    r = b.report()
    assert r["n_unsettled"] == 1 and r["passed"] is None and abs(r["max_abs_diff"] - 1e-5) < 1e-8
    b.check._stop()


def test_a_wrong_value_at_the_start_is_not_swallowed(monkeypatch):
    """mcmc_fit must raise, not move to the pool: earlier segments may come from the same likelihood."""
    import tahr.mcmc.backends as B

    def wrong(*a, **k):
        raise LikelihoodMismatch("at the starting point")
    monkeypatch.setattr(B, "make_thread_backend", wrong)
    with pytest.raises(LikelihoodMismatch):
        _fit("chunked_marg_constant", "threads")


def test_a_process_that_dies_while_closing_is_not_restarted():
    spec, y0 = synthetic_problem(np.random.default_rng(9))
    b = ThreadBackend(spec, 1)
    b(y0[None])
    b.check.wait()
    b.check.max_fraction, b.check.budget = 1.0, 1e9
    b.check._proc.kill()
    b.check._proc.join()
    b.check._sent = 0.0                                                # a comparison was in flight
    with pytest.warns(RuntimeWarning, match="given up"):
        b.close()
    assert b.check._proc is None and b.report()["n_lost"] == 1


def test_close_inside_an_except_block_still_checks():
    spec, y0 = synthetic_problem(np.random.default_rng(8))
    try:
        raise ValueError("handled")
    except ValueError:
        b = ThreadBackend(spec, 1)
        D = b.f.data[0]
        b.f.data[0] = D._replace(ivar=D.ivar * (1 + 1e-6))
        b(y0[None])
        with pytest.raises(LikelihoodMismatch):
            b.close()


def test_close_does_not_hide_another_error():
    spec, y0 = synthetic_problem(np.random.default_rng(6))
    b = ThreadBackend(spec, 1, y_check=y0)
    D = b.f.data[0]
    b.f.data[0] = D._replace(ivar=D.ivar * (1 + 1e-6))
    with pytest.raises(KeyError):
        try:
            b(y0[None])
            raise KeyError("the first error")
        finally:
            b.close()


def test_no_warning_in_a_normal_run():
    spec, y0 = synthetic_problem(np.random.default_rng(4))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.filterwarnings("ignore", message=".*fork.*")
        with ThreadBackend(spec, 2, y_check=y0) as b:
            b(y0[None] + 0.01)
    assert b.report()["n_checked"] == 1
