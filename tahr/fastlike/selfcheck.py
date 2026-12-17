"""Is a fast log-posterior value the same number as the reference's, up to rounding?

:func:`agreement` compares one value with a reference twin and measures what "up to rounding" means at that
point. :class:`SelfCheck` does it DURING a run, for a random sample of the sampler's own evaluations, in a
separate process with its own random stream, so the chain is unaffected.

The criterion: ``|d| <= 1e-10 + 1e-14 quad0``, quad0 = sum
r0^2 W being the size of the numbers the likelihood subtracts; where that fails because the continuum's normal
matrix is badly conditioned (nearly collapsed knots), ``|d| <=`` twice the spread of the reference's own value
under row reorderings. That spread is itself an estimate from six evaluations, and the reference has an error of its
own, so a correct value can miss it by a little. Verification scripts then report the point. A RUNNING fit instead
asks the 80-bit referee (:mod:`tahr.fastlike.extended`) whether the value matches the true one to the same
tolerance, or to twice the error that the reference itself makes at that point, and stops only if it does not.
The rounding of the knots' Jacobian, which both codes share, is worked out and judged on its own.

This module MUST NOT import jax or tahr (see ``fastlike/model.py``).
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
import warnings

import numpy as np

from . import extended
from .batch import BatchLogPosterior, make_reference
from .model import NumpyLogPosterior
from .pool import _limit_worker_threads

__all__ = ["LikelihoodMismatch", "agreement", "SelfCheck", "ThreadBackend"]


class LikelihoodMismatch(RuntimeError):
    """The fast likelihood differs from the reference by more than rounding."""


def _parts(twin):
    return [twin] if isinstance(twin, NumpyLogPosterior) else list(twin.twins)


def _model_parts(t, x):
    """(m0, M or None) of one dataset twin at the likelihood pixels."""
    s, c = t.s, t.s.continuum
    e = t._absorption(x)
    if c is None or not c.marginal:
        c0 = 1.0
        if c is not None:
            c0, B, _ = t._continuum_parts(x)
            c0 = c0 + B @ t._coef_values(x)
        return (e * c0 if s.mode == "identity" else t._m_sel(e * c0)), None
    if s.mode == "identity":
        c0, B, _ = t._continuum_parts(x)
        return e * c0, e[:, None] * B
    m0 = t._m_sel(e * c.c0_eval)
    if t._col_plan is None:
        return m0, t._marginal_columns_full(e, x)
    M = np.zeros((s.sel_full.shape[0], t._col_plan.n_c))
    M[t._col_plan.rows] = t._marginal_columns_restricted(e, x)
    return m0, M


def agreement(ref, y, lp, *, strict=True, seed=1):
    """Compare ``lp`` with ``ref(y)``. Returns a dict: ``ok``, ``d`` (signed difference), ``tol``, ``rule``
    (which criterion set ``tol``), ``ref``. ``strict=False``: a value outside ``tol`` is still ok if the 80-bit
    referee finds it as close to the truth as rounding lets the reference be (its findings are under ``referee``;
    where the platform has no 80-bit numbers, ten times ``tol`` is accepted instead)."""
    y = np.asarray(y, np.float64)
    r = float(ref(y))
    out = {"ref": r, "d": float(lp) - r, "tol": 1e-10, "rule": "1e-10"}
    if not (np.isfinite(r) and np.isfinite(lp)):
        out.update(ok=bool(r == lp), d=0.0 if r == lp else float("inf"), rule="same non-finite value")
        return out
    d = abs(out["d"])
    if d <= out["tol"]:
        return {**out, "ok": True}
    x = _parts(ref)[0]._y_to_x_and_logjac(y)[0]
    mm = [(t, *_model_parts(t, x)) for t in _parts(ref)]
    quad0 = sum(float(np.sum((t.s.flux_sel - m0) ** 2 * t.s.inv_var_sel)) for t, m0, _ in mm)
    out.update(tol=1e-10 + 1e-14 * quad0, rule="1e-10 + 1e-14 quad0")
    if d <= out["tol"]:
        return {**out, "ok": True}
    rng, spread = np.random.default_rng(seed), 0.0
    for t, m0, M in mm:
        if M is None:
            continue
        vals = [t._marginal_ll(m0, M)]
        for _ in range(5):
            try:
                vals.append(_permuted_ll(t, m0, M, rng.permutation(M.shape[0])))
            except np.linalg.LinAlgError:            # no value in this order: says nothing about the one compared
                continue
        spread += max(vals) - min(vals)
    if 2 * spread > out["tol"]:
        out.update(tol=2 * spread, rule="2 x spread under row reordering")
    if d <= out["tol"]:
        return {**out, "ok": True}
    if strict:
        return {**out, "ok": False}
    if not extended.AVAILABLE:
        return {**out, "ok": bool(d <= 10 * out["tol"]), "referee": None}
    judged = extended.referee(ref, y, lp, out["tol"])
    return {**out, "ok": judged["ok"], "referee": judged}


def _permuted_ll(t, m0, M, perm):
    """The twin's own marginal formula with the rows in another order."""
    from scipy.linalg import solve_triangular
    s, c = t.s, t.s.continuum
    W, r0, Mp = s.inv_var_sel[perm], (s.flux_sel - m0)[perm], M[perm]
    MW = Mp * W[:, None]
    L = np.linalg.cholesky(Mp.T @ MW + np.diag(1.0 / (c.sigma_c * c.sigma_c)))
    z = solve_triangular(L, MW.T @ r0 + c.mu / (c.sigma_c * c.sigma_c), lower=True)
    return float(-0.5 * np.sum(r0 * W * r0) - 0.5 * np.sum((c.mu / c.sigma_c) ** 2) + 0.5 * np.sum(z * z)
                 - np.sum(np.log(np.diag(L))) - np.sum(np.log(c.sigma_c))
                 - r0.shape[0] * 0.5 * np.log(2 * np.pi) + 0.5 * np.sum(np.log(W)))


# ------------------------------------------------------------------------------- during a run
def _worker(spec, voigt, conn, parents_end):
    """The checking process: receives (y, lp), answers with :func:`agreement`'s dict. Ends with the run, also when
    the run is killed: it holds no copy of the run's end of the pipe, and looks for its parent once a minute."""
    parents_end.close()
    _limit_worker_threads()
    ref = make_reference(spec, voigt)
    parent = mp.parent_process()
    while True:
        try:
            while not conn.poll(60.0):
                if parent is not None and not parent.is_alive():
                    return
            y, lp = conn.recv()
        except (EOFError, OSError):
            return
        t0 = time.process_time()
        try:
            a = agreement(ref, y, lp)
            cpu = time.process_time() - t0
            if not a["ok"]:
                # the referee can take long: say first that there is something to settle
                conn.send({"unsettled": {**a, "y": y}})
                a = agreement(ref, y, lp, strict=False)
        except np.linalg.LinAlgError as exc:
            # the reference has no value here (normal matrix not positive definite), the fast code gave one
            a = {"ok": False, "ref": float("nan"), "d": float("inf"), "tol": 1e-10, "rule": repr(exc)}
            cpu = time.process_time() - t0
        except Exception as exc:  # noqa: BLE001 -- out of memory, say: no verdict on the likelihood
            conn.send({"error": repr(exc)})
            return
        conn.send({**a, "y": y, "cpu_s": cpu, "cpu_referee_s": time.process_time() - t0 - cpu})


class SelfCheck:
    """Repeat a random sample of evaluations with the reference, in one extra process.

    At most ``max_fraction`` of the evaluations, and no more CPU time than ``budget`` times that of the fast
    likelihood (one comparison is always made, at the start; the referee's rare and long evaluations are reported
    but do not use up that budget). :meth:`offer` never waits. If the process dies or
    does not answer for ``patience_s`` it is started again, with a warning; after three losses the rest of the
    run goes unchecked, and both :meth:`report` and a warning say so. A difference above the rounding criterion
    whose referee never answered counts as ``n_unsettled``: the run goes on, but it has not passed."""

    def __init__(self, spec, voigt, *, budget=0.02, max_fraction=0.005, seed=20261215, patience_s=1800.0):
        self.budget, self.max_fraction, self.patience_s = float(budget), float(max_fraction), float(patience_s)
        self._rng = np.random.default_rng(seed)
        self._args = (spec, voigt)
        self._proc = self._conn = None
        self._sent = None                            # when the comparison in flight was sent
        self.n_eval = self.n_checked = self.n_lost = self.n_refereed = 0
        self.n_unsettled = 0
        self.cpu_fast = self.cpu_ref = self.cpu_referee = 0.0
        self._unsettled = None                       # the difference in flight that only the referee can settle
        self.max_abs_diff = self.max_over_tol = 0.0
        self.failed = None
        self._closing = False
        self._ambient = sys.exc_info()[1]            # an exception already being handled when the run started
        self._start()

    def _start(self):
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        self._conn, theirs = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(*self._args, theirs, self._conn), daemon=True)
        self._proc.start()
        theirs.close()
        self._sent = None

    def _stop(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.join()
            self._conn.close()
        self._proc = self._conn = self._sent = None

    def _lost(self, why):
        self._stop()
        self.n_lost += 1
        why += self._give_up_unsettled()
        again = self.n_lost < 3 and not self._closing
        warnings.warn(f"the process that checks the likelihood {why} after {self.n_checked} comparisons; "
                      + ("it is started again" if again else "this comparison is given up" if self._closing
                         else "the rest of this run is NOT checked"),
                      RuntimeWarning, stacklevel=3)
        if again:
            self._start()

    def _give_up_unsettled(self):
        """Count a difference above rounding that will not be settled; returns the words for the warning."""
        r, self._unsettled = self._unsettled, None
        if r is None:
            return ""
        self.n_unsettled += 1
        self.max_abs_diff = max(self.max_abs_diff, abs(r["d"]))
        self.max_over_tol = max(self.max_over_tol, abs(r["d"]) / r["tol"])
        return f" while settling a difference of {r['d']:.3g} in ln L (rounding allows {r['tol']:.3g})"

    def _take(self, timeout=0.0):
        """Collect the answer if there is one; notice a process that will never give one."""
        if self._sent is None:
            return
        try:
            if not self._conn.poll(timeout):
                if not self._proc.is_alive():
                    self._lost("died")
                elif time.perf_counter() - self._sent > self.patience_s:
                    self._lost(f"did not answer for {self.patience_s:.0f} s")
                return
            r = self._conn.recv()
            if "unsettled" in r:
                self._unsettled = r["unsettled"]
                if not self._conn.poll(timeout):
                    return
                r = self._conn.recv()
        except (EOFError, OSError):
            self._lost("died")
            return
        if "error" in r:
            self._lost(f"failed with {r['error']}")
            return
        self._sent = self._unsettled = None
        self.n_checked += 1
        self.cpu_ref += r["cpu_s"]
        self.cpu_referee += r["cpu_referee_s"]
        self.n_refereed += bool(r.get("referee"))
        self.max_abs_diff = max(self.max_abs_diff, abs(r["d"]))
        self.max_over_tol = max(self.max_over_tol, abs(r["d"]) / r["tol"])
        if not r["ok"]:
            self.failed = r
            self._raise()

    def _raise(self):
        r = self.failed
        raise LikelihoodMismatch(
            f"the fast likelihood gave {r['ref'] + r['d']!r} where the reference gives {r['ref']!r} "
            f"(difference {r['d']:.3g}, rounding allows {r['tol']:.3g}: {r['rule']}; 80-bit referee: "
            f"{r.get('referee')}); every sample of this run is "
            f"suspect. Start again with backend='pool' and report this. y = "
            f"{np.array2string(r['y'], precision=17, threshold=10000)}")

    def offer(self, Y, lp, cpu_s):
        self.n_eval += len(lp)
        self.cpu_fast += cpu_s
        if self.failed is not None:
            self._raise()
        self._take()
        if self._sent is None and self._proc is not None and (
                self.n_checked == 0 or (self.cpu_ref <= self.budget * self.cpu_fast
                                        and self.n_checked < self.max_fraction * self.n_eval)):
            i = int(self._rng.integers(len(lp)))
            try:
                self._conn.send((np.array(Y[i]), float(lp[i])))
                self._sent = time.perf_counter()
            except OSError:
                self._lost("died")

    def wait(self, timeout=120.0):
        """Wait for the comparison in flight, if any."""
        self._take(timeout)

    def report(self):
        return {"n_eval": int(self.n_eval), "n_checked": int(self.n_checked), "n_lost": int(self.n_lost),
                "n_refereed": int(self.n_refereed), "n_unsettled": int(self.n_unsettled),
                # None: no verdict, because nothing was compared, the checks ended early or one was never settled
                "passed": (False if self.failed is not None else None if not self.n_checked or self.n_unsettled
                           or self.n_lost >= 3 else True),
                "max_abs_diff": float(self.max_abs_diff),
                "max_diff_over_rounding": float(self.max_over_tol),
                "cpu_fraction": float(self.cpu_ref / self.cpu_fast) if self.cpu_fast else 0.0,
                "cpu_fraction_referee": float(self.cpu_referee / self.cpu_fast) if self.cpu_fast else 0.0}

    def close(self):
        """Wait for the comparison in flight (5 minutes at most) and stop the process. A failed comparison is
        raised, unless another exception is already on its way out."""
        if self._proc is None:
            return
        busy = sys.exc_info()[1] not in (None, self._ambient)
        self._closing = True
        try:
            if self._sent is not None and not busy:
                self._take(timeout=300.0)
                if self._sent is not None:
                    self.n_lost += 1
                    warnings.warn("the last comparison of this run with the reference was not finished after 5 "
                                  "minutes and is given up" + self._give_up_unsettled(), RuntimeWarning, stacklevel=2)
        finally:
            self._stop()
        if self.n_eval and not self.n_checked and not busy:
            warnings.warn("no evaluation of this run was compared with the reference: the checking process "
                          "never answered", RuntimeWarning, stacklevel=2)


class ThreadBackend:
    """Batched log-posterior ``(B, n) -> (B,)`` on threads, checking itself as it runs.

    ``y_check``: points compared with the reference before anything else (``LikelihoodMismatch`` on failure)."""

    start_method = "threads"

    def __init__(self, spec, n_threads, voigt=None, *, y_check=None, self_check=True):
        self.f = BatchLogPosterior(spec, n_threads, voigt=voigt)
        self.voigt, self.n_processes = self.f.voigt, self.f.n_threads
        self.n_params, self.spec = self.f.n_params, spec
        self.check = SelfCheck(spec, self.voigt) if self_check else None      # forks before any thread starts
        for y in ([] if y_check is None else np.atleast_2d(y_check)):
            a = agreement(self.f.reference, y, self.f(y), strict=False)
            if not a["ok"]:
                self.close()
                raise LikelihoodMismatch(f"thread backend: {a} at the starting point")

    def __call__(self, y_batch):
        Y = np.atleast_2d(np.asarray(y_batch, np.float64))
        t0 = time.perf_counter()
        lp = self.f(Y)
        if self.check is not None:
            self.check.offer(Y, lp, (time.perf_counter() - t0) * min(self.n_processes, len(lp)))
        return lp

    def report(self):
        """What ``MCMCResult.diagnostics["likelihood_check"]`` holds."""
        out = {"voigt": self.voigt, "threads": self.n_processes, "n_reference_fallback": self.f.n_fallback}
        return {**out, **(self.check.report() if self.check is not None else {"n_checked": 0})}

    def close(self):
        """Stop the checking process (idempotent); raises ``LikelihoodMismatch`` if its last comparison failed."""
        if self.check is not None:
            self.check.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
