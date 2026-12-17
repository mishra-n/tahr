"""The log-posterior in 80-bit arithmetic: the judge between two double-precision values.

Where continuum knots nearly coincide, the normal matrix of the marginalized continuum is badly conditioned, and
two correct double-precision codes can differ by more than either would be expected to. Then neither is "the"
reference; :func:`referee` computes the true value and asks whether the new one matches THAT to rounding.

Slow (seconds), used only at such points. Needs a ``long double`` wider than ``double`` (x86; not Apple silicon):
see :data:`AVAILABLE`.

This module MUST NOT import jax or tahr (see ``fastlike/model.py``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["AVAILABLE", "extended_logpost", "referee"]

AVAILABLE = bool(np.finfo(np.longdouble).eps < 1e-18)


def _parts(twin):
    return list(getattr(twin, "twins", [twin]))


def _marginal(s, m0, M):
    """The formula of NumpyLogPosterior._marginal_ll with a plain Cholesky, in long double."""
    ld, c = np.longdouble, s.continuum
    W, r0 = np.asarray(s.inv_var_sel, ld), np.asarray(s.flux_sel, ld) - m0
    sig2, mu = np.asarray(c.sigma_c, ld) ** 2, np.asarray(c.mu, ld)
    MW = M * W[:, None]
    A, b, n = M.T @ MW + np.diag(1 / sig2), MW.T @ r0 + mu / sig2, mu.size
    L, z = np.zeros((n, n), ld), np.zeros(n, ld)
    for j in range(n):
        L[j, j] = np.sqrt(A[j, j] - np.sum(L[j, :j] ** 2))
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
        z[j] = (b[j] - L[j, :j] @ z[:j]) / L[j, j]
    return (-np.sum(r0 * W * r0) / 2 - np.sum(mu * mu / sig2) / 2 + np.sum(z * z) / 2 - np.sum(np.log(np.diag(L)))
            - np.sum(np.log(sig2)) / 2 - r0.size * np.log(2 * ld(np.pi)) / 2 + np.sum(np.log(W)) / 2)


def _transform(s, y):
    """(x, log|dx/dy|, largest rounding error that a double-precision log|dx/dy| may have) in 80-bit arithmetic.

    Ordered parameters fill what the previous one left: ``gap -> gap (1 - z)``. Double precision gets that gap by
    subtracting two nearly equal numbers (bound - knot), so once knots have piled up against the bound its relative
    error is eps bound / gap, not eps, and the logarithm of it is off by as much. Likewise 1 - z for z next to 1.
    The bound here is the first-order sum of exactly these errors; it is infinite where a gap is lost altogether."""
    ld, eps = np.longdouble, 4 * np.finfo(float).eps
    yl = np.asarray(y, ld)
    z, log_z, log_1mz = 1 / (1 + np.exp(-yl)), -np.logaddexp(ld(0), -yl), -np.logaddexp(ld(0), yl)
    lo, hi = np.asarray(s.lo_axis, ld), np.asarray(s.hi_axis, ld)
    x = lo + (hi - lo) * z
    lj = np.log(hi - lo) + log_z + log_1mz
    err = eps * (8 + np.abs(lj) + np.exp(-log_1mz))              # the last term: 1 - z
    for gi, a, b in s.ordered_groups:
        gap, rel = ld(b) - ld(a), ld(0)
        for i in gi:
            rel = rel + eps * max(abs(ld(a)), abs(ld(b))) / gap  # the subtraction, on top of the gap's own error
            lj[i] = np.log(gap) + log_z[i] + log_1mz[i]
            err[i] += rel if rel < 0.1 else np.inf
            gap = gap * np.exp(log_1mz[i])
            rel = rel + eps * np.exp(-log_1mz[i])
            x[i] = ld(b) - gap
    return x, np.sum(lj), float(np.sum(err))


def extended_logpost(ref, y):
    """The log-posterior at ``y`` in 80-bit arithmetic. Written anew: transforms, spline basis, normal matrix,
    likelihood. The LSF is the reference's full chunked operator (``_lsf_apply``), not the per-pixel plans that
    today's code and the compiled one share. exp(-tau), the derived priors and the pixel sets are the
    reference's, in double precision, so an error in THOSE is not seen here. Marginalized or fixed continuum."""
    ld = np.longdouble
    s0 = _parts(ref)[0].s
    yl = np.asarray(y, ld)
    x, lj, _ = _transform(s0, yl)
    total = lj
    for i in range(x.size):
        if s0.axis_log[i] and not s0.prior_log[i]:
            total += np.log(ld(10)) * x[i]
        elif s0.prior_log[i] and not s0.axis_log[i]:
            total -= np.log(np.abs(x[i]))
    xd = _parts(ref)[0]._y_to_x_and_logjac(np.asarray(y, float))[0]
    total += _parts(ref)[0]._derived_prior(xd)
    for t in _parts(ref):
        s, c = t.s, t.s.continuum
        e = np.asarray(t._absorption(xd), ld)
        full = np.ones(s.n_wave, ld)
        full[s.eval_idx] = e * (1 if c is None else np.asarray(c.c0_eval, ld))
        m0 = t._lsf_apply(full)[s.sel_full]
        if c is None:
            r, W = np.asarray(s.flux_sel, ld) - m0, np.asarray(s.inv_var_sel, ld)
            total += np.sum(-r * r * W / 2 + np.log(W) / 2) - r.size * np.log(2 * ld(np.pi)) / 2
            continue
        inside = np.zeros(s.n_wave, bool)
        for a, b in zip(s.chunk_starts, s.chunk_stops):
            inside[a:b] = True
        base, cols = t._lsf_apply(np.zeros(s.n_wave, ld)), []
        for p in c.pieces:
            loc = np.array([x[v] if k == "x" else ld(v) for k, v in p.loc_src], ld)
            a, b = ld(p.dom_lo), ld(p.dom_hi)
            if any(k == "x" for k, _ in p.loc_src):
                d, n, top = (b - a) / 1000, loc.size, -np.inf
                for i in range(n):
                    top = max(top, min(max(loc[i], a + d), b - d) - i * d)
                    loc[i] = min(top + i * d, b - d * (n - i))
            K = np.concatenate([[a], loc, [b]]) if p.anchor_edges else loc
            for col in _cardinal_splines(K, p.bc_type, np.asarray(s.wave_eval[p.eval_sel], ld)):
                full = np.zeros(s.n_wave, ld)
                full[s.eval_idx[p.eval_sel]] = e[p.eval_sel] * col
                full[~inside] = 0
                cols.append((t._lsf_apply(full) - base)[s.sel_full])
        total += _marginal(s, m0, np.array(cols).T)
    return total


def _cardinal_splines(K, bc, w):
    """Every cardinal cubic spline on knots ``K`` at ``w``, dense Gaussian elimination with pivoting."""
    n, ld = K.size, np.longdouble
    h = np.diff(K)
    A, R = np.zeros((n, n), ld), np.zeros((n, n), ld)
    for i in range(n):
        if i in (0, n - 1) and bc == "natural" or n == 2:
            A[i, i] = 1
            continue
        if i > 0:
            A[i, i - 1] += h[i - 1]
            A[i, i] += 2 * h[i - 1]
            R[i, i] -= 6 / h[i - 1]
            R[i, i - 1] += 6 / h[i - 1]
        if i < n - 1:
            A[i, i + 1] += h[i]
            A[i, i] += 2 * h[i]
            R[i, i] -= 6 / h[i]
            R[i, i + 1] += 6 / h[i]
    for i in range(n):
        p = i + int(np.argmax(np.abs(A[i:, i])))
        A[[i, p]], R[[i, p]] = A[[p, i]], R[[p, i]]
        for j in range(n):
            if j != i:
                f = A[j, i] / A[i, i]
                A[j] -= f * A[i]
                R[j] -= f * R[i]
    M = R / np.diag(A)[:, None]
    w = np.minimum(np.maximum(w, K[0]), K[-1])
    s = np.clip(np.searchsorted(K, w, side="right") - 1, 0, n - 2)
    t = (w - K[s]) / h[s]
    o = 1 - t
    for k in range(n):
        yield (o * (s == k) + t * (s + 1 == k) + ((o ** 3 - o) * M[s, k] + (t ** 3 - t) * M[s + 1, k]) * h[s] ** 2 / 6)


def referee(ref, y, lp, tol, *, copies=15, shift=1e-9, seed=2):
    """Is ``lp`` as close to the true (80-bit) value as the reference's own rounding lets the reference be?

    Two sources of rounding are judged apart.

    1. log|dx/dy| of ordered knots that have piled up against their bound (:func:`_transform`). Both codes evaluate
       the same formula, so they make the same error, always to the same side. It is computed exactly, must be
       within its theoretical bound (``jacobian_ok``), and is then taken out of every number below.
    2. Everything else, mostly the continuum's normal matrix. ``ok`` needs ``lp`` within ``tol`` of the truth, or at
       most twice as far from it as the reference gets at this point. One evaluation does not tell how far that is:
       where the matrix is badly conditioned the error is a random number, and so is ``tol`` (an estimate from six
       evaluations; 2e-9 to 1e-7 at one and the same point of a real fit). So the reference is also evaluated at
       ``copies`` points ``shift`` away, where every rounding falls differently and nothing else changes; each is
       compared with the true value there, and its largest error counts. That is accepted as rounding only if it
       behaves like rounding: within ``10 tol``, or scattered around zero (mean within four standard errors).
       If not, the two codes may share an error, and nothing is accepted on the reference's account.

    Returns ``today`` (reference - truth) and ``new`` (lp - truth), both with everything in, ``jacobian`` (part 1),
    ``today_largest`` (part 2) and ``ok``."""
    t, s = _parts(ref)[0], _parts(ref)[0].s

    def error(v, y):
        """(part 2 of v - truth, part 1, is part 1 within its bound)"""
        _, lj, bound = _transform(s, y)
        jac = float(np.longdouble(t._y_to_x_and_logjac(y)[1]) - lj)
        return float(np.longdouble(v) - extended_logpost(ref, y)) - jac, jac, bool(abs(jac) <= bound)

    y = np.asarray(y, np.float64)
    (a, jac, fine), (b, *_) = error(ref(y), y), error(lp, y)
    out = {"today": a + jac, "new": b + jac, "jacobian": jac, "jacobian_ok": fine, "today_largest": abs(a)}
    if abs(b) <= tol or not fine:
        return {**out, "ok": bool(fine)}
    rng, e = np.random.default_rng(seed), [a]
    for _ in range(copies):
        yk = y + shift * rng.standard_normal(y.size)
        try:
            v = ref(yk)
        except np.linalg.LinAlgError:               # no value there
            continue
        if np.isfinite(v):                          # next to a region of zero prior
            e.append(error(v, yk)[0])
    largest = max(map(abs, e))
    rounding = largest <= 10 * tol or abs(np.mean(e)) <= 4 * np.std(e) / np.sqrt(len(e))
    return {**out, "today_largest": largest, "ok": bool(rounding and abs(b) <= 2 * largest)}
