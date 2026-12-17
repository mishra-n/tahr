"""The NumPy twin's likelihood as one compiled call over all walkers, on threads.

:class:`BatchLogPosterior` evaluates exactly the formulas of :class:`tahr.fastlike.model.NumpyLogPosterior`
(which stays the reference) in numba: the y -> x transforms, every line's optical depth, the spline basis of
the continuum, the LSF at the likelihood pixels, and the marginal (or fixed-continuum) likelihood. It is built
FROM a reference twin, so the pixel sets, LSF plans and column plans are that twin's own. Walkers are shared
out over threads, each with its own scratch memory; a walker is always computed by one thread from start to
finish, so the result does not depend on the number of threads.

Differences from the reference are rounding only (order of sums; a tridiagonal elimination where the twin calls
LAPACK), plus the Voigt function when ``voigt="table"`` (:mod:`tahr.fastlike.voigt_table`), which is compared
with the exact function instead. No fastmath, no approximations.

Not covered, ``NotImplementedError`` (use the process pool): sampled continuum coefficients, no instrument LSF,
unsorted pixels or overlapping LSF chunks, knot locations that are partly sampled or on a log axis.

A walker the kernel cannot do itself (a line with damping above 0.5, or a normal matrix that is not positive
definite) is handed to the reference twin, and counted in :attr:`BatchLogPosterior.n_fallback`.

This module MUST NOT import jax or tahr (see ``fastlike/model.py``).
"""

from __future__ import annotations

import glob
import hashlib
import os
import threading
from collections import namedtuple

import numpy as np

from . import voigt as _v
from ._constants import C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI, THERMAL_B_COEF
from .model import (_HALF_LN_2PI, JointNumpyLogPosterior, NumpyLogPosterior, _TauPlan)
from .spec import JointFrozenSpec
from .voigt_table import (_JIT, _tau_table_kernel, load_table, njit, table_available, tau_exact)

__all__ = ["BatchLogPosterior", "ExactVoigtLogPosterior", "make_reference", "default_voigt"]

_TINY = 1e-300
_LN10 = float(np.log(10.0))
_U = np.uint64

# columns of the LSF block table and of its run table (see _flat_blocks)
Q0, Q1, POS, A0, NBUF, K0, K1, U0, U1, R0, R1, M0, FILL, TAIL, COL0, NK = range(16)
S0, NOUT, OUT0, NR, G0 = range(5)
# columns of the piece table
P_S0, P_NR, P_NK, P_COL0, P_BS, P_LOC0, P_CLAMPED, P_B0, P_B1 = range(9)
# scratch arrays, in the order of DataPlan.wo
(W_VALS, W_OPZ, W_SD, W_A, W_CF, W_WT, W_NU, W_TAU, W_E, W_C, W_MSEL, W_R0, W_RW, W_BUF, W_V, W_M, W_X,
 W_TMP, W_SPL, W_NORM, W_B) = range(21)

SpacePlan = namedtuple("SpacePlan", ["lo", "hi", "logw", "corr", "g_ptr", "g_idx", "g_lo", "g_hi", "derived"])
DataPlan = namedtuple("DataPlan", [
    # lines
    "is_log", "consts", "nu0", "gamma", "fosc", "mass", "N_idx", "v_idx", "z", "ptr", "b_kind", "b_i1", "b_i2",
    "b_c", "wave", "seg", "mono", "off_idx", "off_mask",
    # model at the likelihood pixels: static part + response to the pixels that vary
    "flux", "ivar", "m_base", "m_q", "m_c0", "m_blk", "m_run", "m_pos", "m_kr", "m_g", "m_fr", "m_fT", "m_fq",
    "m_pr", "m_pq",
    # continuum columns
    "pc", "pc_dom", "loc_idx", "Bs", "c_blk", "c_run", "c_pos", "c_kr", "c_g", "c_tail", "pair_ptr", "pairs",
    "env", "prec", "bmu", "const",
    # scratch offsets
    "wo"])
# the series constants of tahr.fastlike.voigt's kernel, passed through unchanged
OldVoigt = namedtuple("OldVoigt", ["exp_a2n2", "a2n2", "s1_num", "s1_den"])


# ------------------------------------------------------------------------------- small kernels
@njit(**_JIT)
def _dot(a, b):
    """sum a*b in 8 interleaved partial sums (unsigned indices: no negative-index branch)."""
    n = a.size
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    i = _U(0)
    for _ in range(n >> 3):
        s0 += a[i] * b[i]
        s1 += a[i + _U(1)] * b[i + _U(1)]
        s2 += a[i + _U(2)] * b[i + _U(2)]
        s3 += a[i + _U(3)] * b[i + _U(3)]
        s4 += a[i + _U(4)] * b[i + _U(4)]
        s5 += a[i + _U(5)] * b[i + _U(5)]
        s6 += a[i + _U(6)] * b[i + _U(6)]
        s7 += a[i + _U(7)] * b[i + _U(7)]
        i += _U(8)
    t = 0.0
    for k in range((n >> 3) << 3, n):
        t += a[k] * b[k]
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + t


@njit(**_JIT)
def _conv(v, buf, kr):
    """v[i] = sum_u kr[u] * buf[i + u] (kr: the kernel reversed), four taps per pass, in blocks that fit L1."""
    n, K = v.size, kr.size
    for i in range(n):
        v[i] = 0.0
    for lo in range(0, n, 512):
        hi = min(lo + 512, n)
        m = hi - lo
        o = v[lo:hi]
        u = 0
        while u + 4 <= K:
            k0, k1, k2, k3 = kr[u], kr[u + 1], kr[u + 2], kr[u + 3]
            p = lo + u
            b0, b1, b2, b3 = buf[p:p + m], buf[p + 1:p + 1 + m], buf[p + 2:p + 2 + m], buf[p + 3:p + 3 + m]
            for i in range(o.size):
                o[i] += k0 * b0[i] + k1 * b1[i] + k2 * b2[i] + k3 * b3[i]
            u += 4
        while u < K:
            k0 = kr[u]
            b0 = buf[lo + u:lo + u + m]
            for i in range(o.size):
                o[i] += k0 * b0[i]
            u += 1


@njit(**_JIT)
def _conv_block(b, run, pos, kr, g, src, buf, v, out, clear):
    """Add one block's response to ``out``: scatter ``src`` into the zero-padded buffer, convolve each run of
    output pixels, pick the likelihood pixels."""
    nb = b[NBUF]
    bf = buf[0:nb]
    if clear:
        for i in range(bf.size):
            bf[i] = 0.0
    nq = b[Q1] - b[Q0]
    if b[POS] < 0:
        seg = bf[b[A0]:b[A0] + nq]
        for i in range(seg.size):
            seg[i] = src[i]
    else:
        ps = pos[b[POS]:b[POS] + nq]
        for i in range(ps.size):
            bf[ps[i]] = src[i]
    k = kr[b[K0]:b[K1]]
    for u in range(b[U0], b[U1]):
        r = run[u]
        vv = v[0:r[NOUT]]
        _conv(vv, bf[r[S0]:r[S0] + r[NOUT] + k.size - 1], k)
        o = out[r[OUT0]:r[OUT0] + r[NR]]
        if r[G0] < 0:
            for i in range(o.size):
                o[i] += vv[i]
        else:
            gg = g[r[G0]:r[G0] + r[NR]]
            for i in range(o.size):
                o[i] += vv[gg[i]]


# ------------------------------------------------------------------------------- sampling space
@njit(**_JIT)
def _to_x(y, X, x):
    """x(y) and the log prior terms that go with it: log |dx/dy|, the prior corrections and the derived
    (T, b_NT) prior. NumpyLogPosterior._y_to_x_and_logjac + _prior_correction + _derived_prior."""
    lj = 0.0
    for i in range(y.size):
        s = 1.0 / (1.0 + np.exp(-y[i]))
        x[i] = X.lo[i] + (X.hi[i] - X.lo[i]) * s
        lj += X.logw[i] + np.log(s) + np.log1p(-s)
    for g in range(X.g_lo.size):
        lo_g, hi_g = X.g_lo[g], X.g_hi[g]
        prev, plain, ordered = lo_g, 0.0, 0.0
        for k in range(X.g_ptr[g], X.g_ptr[g + 1]):
            i = X.g_idx[k]
            z = 1.0 / (1.0 + np.exp(-y[i]))
            lz = np.log(max(z, _TINY))
            l1 = np.log(max(1.0 - z, _TINY))
            plain += np.log(hi_g - lo_g) + lz + l1
            ordered += np.log(max(hi_g - prev, _TINY)) + lz + l1
            prev = prev + (hi_g - prev) * z
            x[i] = prev
        lj = lj - plain + ordered
    pc = 0.0
    for i in range(y.size):
        if X.corr[i] == 1:
            pc += _LN10 * x[i]
        elif X.corr[i] == 2:
            pc -= np.log(abs(x[i]) + _TINY)
    dp = 0.0
    for t in range(X.derived.shape[0]):
        d = X.derived[t]
        b, f = x[int(d[0])], x[int(d[1])]
        c2 = d[3] * d[3]
        T = (1.0 - f) * b * b * d[2] / c2
        bnt = b * np.sqrt(max(f, 0.0))
        if not (T >= d[5] and T <= d[6] and bnt >= d[8] and bnt <= d[9]):
            return -np.inf
        lp = d[10] + 2.0 * np.log(max(b, _TINY)) - 0.5 * np.log(max(f, _TINY))
        if d[4] != 0.0:
            lp -= np.log(max(T, _TINY))
        if d[7] != 0.0:
            lp -= np.log(max(bnt, _TINY))
        dp += lp
    return lj + pc + dp


# ------------------------------------------------------------------------------- one dataset
@njit(**_JIT)
def _lines(x, D, vals, opz, sD, a, cf):
    """Doppler width, damping and strength of every line: _TauPlan.resolve."""
    n = x.size
    for i in range(n):
        vals[i] = 10.0 ** x[i] if D.is_log[i] else x[i]
    for i in range(D.consts.size):
        vals[n + i] = D.consts[i]
    for k in range(opz.size):
        opz[k] = (1.0 + D.z[k]) * (1.0 + vals[D.v_idx[k]] / C_KMS)
    for j in range(sD.size):
        kind = D.b_kind[j]
        if kind == 0:
            th = THERMAL_B_COEF * np.sqrt(vals[D.b_i1[j]] / D.mass[j])
            o = vals[D.b_i2[j]]
            b = np.sqrt(th * th + o * o)
        elif kind == 1:
            f = vals[D.b_i2[j]]
            b = vals[D.b_i1[j]] * np.sqrt(f + (1.0 - f) * D.b_c[j] / D.mass[j])
        elif kind == 2:
            b = vals[D.b_i1[j]]
        else:
            b = D.b_c[j]
        s = b * D.nu0[j] / C_KMS
        sD[j] = s
        a[j] = D.gamma[j] / (4.0 * np.pi * s)
        cf[j] = vals[D.N_idx[j]] * PREFACTOR_TAU_CM2_HZ * D.fosc[j] / (SQRT_PI * s)


@njit(**_JIT)
def _spline_matrix(K, clamped, h, dg, M):
    """Second derivatives at the knots of every cardinal spline: M[knot, column]. The tridiagonal systems of
    tahr.fastlike.model._np_cubic_spline_eval, by elimination (diagonally dominant, so no pivoting)."""
    n = K.size
    for i in range(n - 1):
        h[i] = K[i + 1] - K[i]
    for i in range(n):
        for k in range(n):
            M[i, k] = 0.0
    if n == 2:                                      # straight line, as in the reference
        return
    first, last = (0, n - 1) if clamped else (1, n - 2)
    for i in range(first, last + 1):
        if i > 0:                                   # 6 [(e[i+1] - e[i]) / h[i] - (e[i] - e[i-1]) / h[i-1]]
            M[i, i - 1] += 6.0 / h[i - 1]
            M[i, i] -= 6.0 / h[i - 1]
        if i < n - 1:
            M[i, i] -= 6.0 / h[i]
            M[i, i + 1] += 6.0 / h[i]
        dg[i] = 2.0 * ((h[i - 1] if i > 0 else 0.0) + (h[i] if i < n - 1 else 0.0))
    for i in range(first + 1, last + 1):
        w = h[i - 1] / dg[i - 1]
        dg[i] -= w * h[i - 1]
        for k in range(n):
            M[i, k] -= w * M[i - 1, k]
    for k in range(n):
        M[last, k] /= dg[last]
    for i in range(last - 1, first - 1, -1):
        for k in range(n):
            M[i, k] = (M[i, k] - h[i] * M[i + 1, k]) / dg[i]


@njit(**_JIT)
def _basis_times_e(x, loc, lo, hi, clamped, wq, ee, X, tmp, spl):
    """X[k] = ee * (k-th cardinal spline at wq) for a piece whose interior knots are sampled."""
    n_int = loc.size
    n, nr = n_int + 2, wq.size
    K, h, dg = spl[0:n], spl[n:2 * n], spl[2 * n:3 * n]
    M = spl[3 * n:3 * n + n * n].reshape(n, n)
    d = 1e-3 * (hi - lo)                            # _sep_positions_np: the minimum-gap projection
    run = -np.inf
    K[0], K[n - 1] = lo, hi
    for i in range(n_int):
        q = min(max(x[loc[i]], lo + d), hi - d) - i * d
        run = max(run, q)
        K[i + 1] = min(run + i * d, hi - d * (n_int - i))
    _spline_matrix(K, clamped, h, dg, M)
    i, s = 0, 0
    while i < nr:
        xi = min(max(wq[i], lo), hi)
        while s < n - 2 and K[s + 1] <= xi:
            s += 1
        j = i + 1
        while j < nr and (s == n - 2 or min(max(wq[j], lo), hi) < K[s + 1]):
            j += 1
        w, f = wq[i:j], ee[i:j]
        tt, om, p1, p2 = tmp[i:j], tmp[nr + i:nr + j], tmp[2 * nr + i:2 * nr + j], tmp[3 * nr + i:3 * nr + j]
        x0, hs = K[s], K[s + 1] - K[s]
        h26 = hs * hs / 6.0
        for q in range(w.size):
            t = (min(max(w[q], lo), hi) - x0) / hs
            o = 1.0 - t
            tt[q], om[q] = t, o
            p1[q] = (o * o * o - o) * h26
            p2[q] = (t * t * t - t) * h26
        for k in range(n):
            m1, m2, out = M[s, k], M[s + 1, k], X[k, i:j]
            if k == s:
                for q in range(out.size):
                    out[q] = f[q] * ((om[q] + p1[q] * m1) + p2[q] * m2)
            elif k == s + 1:
                for q in range(out.size):
                    out[q] = f[q] * ((tt[q] + p1[q] * m1) + p2[q] * m2)
            else:
                for q in range(out.size):
                    out[q] = f[q] * (p1[q] * m1 + p2[q] * m2)
        i = j


@njit(**_JIT)
def _columns(x, e, D, buf, v, M, Xw, tmp, spl):
    """Design matrix of the marginalized continuum, block by block (block b, column k, likelihood row r at
    ``M[b[M0] + k * (b[R1] - b[R0]) + r - b[R0]]``)."""
    for ip in range(D.pc.shape[0]):
        p = D.pc[ip]
        if p[P_B1] <= p[P_B0]:
            continue
        nr, nk = p[P_NR], p[P_NK]
        X = Xw[0:nk * nr].reshape(nk, nr)
        ee = e[p[P_S0]:p[P_S0] + nr]
        if p[P_BS] >= 0:
            for k in range(nk):
                Bk, Xk = D.Bs[p[P_BS] + k * nr:p[P_BS] + (k + 1) * nr], X[k]
                for i in range(Bk.size):
                    Xk[i] = ee[i] * Bk[i]
        else:
            _basis_times_e(x, D.loc_idx[p[P_LOC0]:p[P_LOC0] + nk - 2], D.pc_dom[ip, 0], D.pc_dom[ip, 1],
                           p[P_CLAMPED] != 0, D.wave[p[P_S0]:p[P_S0] + nr], ee, X, tmp, spl)
        for ib in range(p[P_B0], p[P_B1]):
            b = D.c_blk[ib]
            nrow = b[R1] - b[R0]
            for k in range(nk):
                out = M[b[M0] + k * nrow:b[M0] + (k + 1) * nrow]
                for i in range(out.size):
                    out[i] = 0.0
                _conv_block(b, D.c_run, D.c_pos, D.c_kr, D.c_g, X[k, b[Q0]:b[Q1]], buf, v, out, k == 0)
                if b[FILL] >= 0:
                    f, tl = X[k, b[FILL]], D.c_tail[b[TAIL]:b[TAIL] + nrow]
                    for i in range(out.size):
                        out[i] += tl[i] * f


@njit(**_JIT)
def _marginal(D, r0, M, mw, A, b):
    """0.5 |z|^2 - sum log diag L of the marginal likelihood; nan if the matrix is not positive definite."""
    nc = D.prec.size
    for i in range(nc):
        for j in range(D.env[i], i + 1):
            A[i, j] = 0.0
        A[i, i] = D.prec[i]
        b[i] = D.bmu[i]
    for ib in range(D.c_blk.shape[0]):
        bi = D.c_blk[ib]
        n = bi[R1] - bi[R0]
        w, rr = D.ivar[bi[R0]:bi[R1]], r0[bi[R0]:bi[R1]]
        for k in range(bi[NK]):
            mk, mwk = M[bi[M0] + k * n:bi[M0] + (k + 1) * n], mw[0:n]
            for i in range(mk.size):
                mwk[i] = mk[i] * w[i]
            ca = bi[COL0] + k
            b[ca] += _dot(mwk, rr)
            for ip in range(D.pair_ptr[ib], D.pair_ptr[ib + 1]):
                q = D.pairs[ip]
                bj = D.c_blk[q[0]]
                lo, hi, nj = q[1], q[2], bj[R1] - bj[R0]
                wa = mwk[lo - bi[R0]:hi - bi[R0]]
                for m in range(k + 1 if q[0] == ib else bj[NK]):
                    o = bj[M0] + m * nj - bj[R0]
                    s = _dot(wa, M[o + lo:o + hi])
                    cb = bj[COL0] + m
                    if ca >= cb:
                        A[ca, cb] += s
                    else:
                        A[cb, ca] += s
    quad, logdet = 0.0, 0.0
    for i in range(nc):                             # Cholesky by rows, inside each row's envelope
        fi = D.env[i]
        for j in range(fi, i):
            f = max(fi, D.env[j])
            A[i, j] = (A[i, j] - _dot(A[i, f:j], A[j, f:j])) / A[j, j]
        dd = A[i, i] - _dot(A[i, fi:i], A[i, fi:i])
        if not dd > 0.0:
            return np.nan
        A[i, i] = np.sqrt(dd)
        b[i] = (b[i] - _dot(A[i, fi:i], b[fi:i])) / A[i, i]
        quad += b[i] * b[i]
        logdet += np.log(A[i, i])
    return 0.5 * quad - logdet


@njit(**_JIT)
def _loglike(x, D, V, O, new_voigt, w):
    """log-likelihood of one dataset at x; nan = not done here (the caller asks the reference)."""
    o = D.wo
    opz, sD, a = w[o[W_OPZ]:o[W_OPZ + 1]], w[o[W_SD]:o[W_SD + 1]], w[o[W_A]:o[W_A + 1]]
    cf, e = w[o[W_CF]:o[W_CF + 1]], w[o[W_E]:o[W_E + 1]]
    vals = w[o[W_VALS]:o[W_VALS + 1]]
    _lines(x, D, vals, opz, sD, a, cf)
    wt = D.wave
    mono = D.mono
    if D.off_idx.size:
        wt = w[o[W_WT]:o[W_WT + 1]]
        for i in range(wt.size):
            wt[i] = 1.0
        for k in range(D.off_idx.size):
            f, mk = 1.0 + vals[D.off_idx[k]] / C_KMS, D.off_mask[k]
            for i in range(wt.size):
                if mk[i]:
                    wt[i] *= f
        for i in range(wt.size):
            wt[i] = D.wave[i] * wt[i]
        for i in range(wt.size - 1):
            if not wt[i + 1] >= wt[i]:
                mono = False
    if new_voigt:
        if _tau_table_kernel(wt, D.seg, D.ptr, opz, D.nu0, sD, a, cf, V, w[o[W_NU]:o[W_NU + 1]],
                             w[o[W_TAU]:o[W_TAU + 1]], w[o[W_C]:o[W_C + 1]].reshape(12, 256), e) != 0:
            return np.nan
    else:
        _v._tau_fused_kernel(wt, D.ptr, opz, D.nu0, sD, a, cf, mono, O.exp_a2n2, O.a2n2, O.s1_num, O.s1_den, e)

    m, buf, v = w[o[W_MSEL]:o[W_MSEL + 1]], w[o[W_BUF]:o[W_BUF + 1]], w[o[W_V]:o[W_V + 1]]
    for i in range(m.size):
        m[i] = D.m_base[i]
    d = w[o[W_TAU]:o[W_TAU + 1]]                    # free again once e is done
    for q in range(D.m_q.size):
        d[q] = e[D.m_q[q]] * D.m_c0[q] - 1.0
    for ib in range(D.m_blk.shape[0]):
        b = D.m_blk[ib]
        _conv_block(b, D.m_run, D.m_pos, D.m_kr, D.m_g, d[b[Q0]:b[Q1]], buf, v, m, True)
    for i in range(D.m_fr.size):
        m[D.m_fr[i]] += D.m_fT[i] * d[D.m_fq[i]]
    for i in range(D.m_pr.size):
        m[D.m_pr[i]] += d[D.m_pq[i]]

    r0, rw = w[o[W_R0]:o[W_R0 + 1]], w[o[W_RW]:o[W_RW + 1]]
    for i in range(r0.size):
        r0[i] = D.flux[i] - m[i]
        rw[i] = r0[i] * D.ivar[i]
    ll = -0.5 * _dot(rw, r0) + D.const
    nc = D.prec.size
    if nc:
        M = w[o[W_M]:o[W_M + 1]]
        _columns(x, e, D, buf, v, M, w[o[W_X]:o[W_X + 1]], w[o[W_TMP]:o[W_TMP + 1]], w[o[W_SPL]:o[W_SPL + 1]])
        ll += _marginal(D, r0, M, rw, w[o[W_NORM]:o[W_NORM + 1]].reshape(nc, nc), w[o[W_B]:o[W_B + 1]])
    return ll


# ------------------------------------------------------------------------------- over walkers
if table_available():
    from numba import prange

    @njit(cache=True, error_model="numpy", parallel=True)
    def _run_space(Y, X, XX, lp, nt):
        n = Y.shape[0]
        for t in prange(nt):
            for i in range(t, n, nt):
                lp[i] = _to_x(Y[i], X, XX[i])

    @njit(cache=True, error_model="numpy", parallel=True)
    def _run_data(XX, D, V, O, new_voigt, W, lp, bad):
        n, nt = XX.shape[0], W.shape[0]
        for t in prange(nt):
            for i in range(t, n, nt):
                if lp[i] > -np.inf and bad[i] == 0:         # a point of zero prior is dead whatever the model
                    ll = _loglike(XX[i], D, V, O, new_voigt, W[t])
                    if np.isnan(ll):
                        bad[i] = 1
                    else:
                        lp[i] += ll


def _drop_stale_cache(folder, sources):
    """Numba reuses a compiled function as long as ITS OWN file is unchanged, but the functions here contain
    compiled code from voigt_table.py, voigt.py and _constants.py as well. So: if any of those files differs from
    when the cache was written, delete the cache. Returns True if it did."""
    h = hashlib.sha256()
    for f in sources:
        with open(f, "rb") as fh:
            h.update(fh.read())
    stamp, now = os.path.join(folder, "fastlike_kernels.sha256"), h.hexdigest()
    try:
        with open(stamp) as fh:
            if fh.read() == now:
                return False
    except OSError:
        pass
    os.makedirs(folder, exist_ok=True)
    for pat in ("batch.*.nb[ic]", "voigt_table.*.nb[ic]"):
        for f in glob.glob(os.path.join(glob.escape(folder), pat)):
            try:
                os.remove(f)
            except FileNotFoundError:               # another process is doing the same
                pass
    with open(f"{stamp}.{os.getpid()}", "w") as fh:
        fh.write(now)
    os.replace(f"{stamp}.{os.getpid()}", stamp)
    return True


if hasattr(getattr(_run_data, "_cache", None) if table_available() else None, "cache_path"):
    _here = os.path.dirname(os.path.abspath(__file__))
    _drop_stale_cache(str(_run_data._cache.cache_path),
                      [os.path.join(_here, f) for f in ("batch.py", "voigt_table.py", "voigt.py", "_constants.py")])

# numba's thread pool takes one parallel call at a time; two fits in two Python threads take turns
_ONE_AT_A_TIME = threading.Lock()


# ------------------------------------------------------------------------------- building the plans
def _cat(xs, dtype):
    xs = [np.atleast_1d(np.asarray(v, dtype)) for v in xs]
    return np.concatenate(xs) if xs else np.zeros(0, dtype)


def _table(rows, ncol):
    return np.asarray(rows, np.int64).reshape(len(rows), ncol)


class _Blocks:
    """Collects LSF blocks in flat arrays. One block = one LSF chunk acting on one stretch of input pixels."""

    def __init__(self):
        self.blk, self.run, self.pos, self.kr, self.g = [], [], [], [], []
        self.n_pos = self.n_kr = self.n_g = 0
        self.max_buf = self.max_v = 0

    def add(self, q0, q1, pos, n_buf, kern, runs, *, r0=0, r1=0, m0=0, fill=-1, tail=-1, col0=0, nk=0):
        """``pos``: buffer positions of the inputs (None: contiguous from len(kern) - 1); ``runs``:
        (first buffer index, n outputs, first output row, n rows, picks or None)."""
        u0 = len(self.run)
        for s0, nout, out0, nr, g in runs:
            assert s0 >= 0 and s0 + nout + kern.size - 1 <= n_buf, "LSF run outside its buffer"
            self.run.append((s0, nout, out0, nr, -1 if g is None else self.n_g))
            self.max_v = max(self.max_v, nout)
            if g is not None:
                self.g.append(g)
                self.n_g += len(g)
        self.blk.append((q0, q1, -1 if pos is None else self.n_pos, kern.size - 1, n_buf, self.n_kr,
                         self.n_kr + kern.size, u0, len(self.run), r0, r1, m0, fill, tail, col0, nk))
        if pos is not None:
            self.pos.append(pos)
            self.n_pos += len(pos)
        self.kr.append(kern[::-1])
        self.n_kr += kern.size
        self.max_buf = max(self.max_buf, n_buf)

    def flat(self):
        return (_table(self.blk, 16), _table(self.run, 5), _cat(self.pos, np.int64), _cat(self.kr, np.float64),
                _cat(self.g, np.int64))


def _no(why):
    raise NotImplementedError(f"thread backend: {why}; use backend='pool'")


def _space_plan(spec):
    s = spec
    al, pl = np.asarray(s.axis_log, bool), np.asarray(s.prior_log, bool)
    corr = np.zeros(s.n_params, np.int64)
    corr[al & ~pl] = 1
    corr[~al & pl] = 2
    g = s.ordered_groups
    der = [(t.i_b_ref, t.i_f_turb, t.ref_mass_amu, t.thermal_b_coef, t.T_log, t.T_lo, t.T_hi, t.bNT_log,
            t.bNT_lo, t.bNT_hi, t.log_norm) for t in s.derived_broadening]
    lo, hi = _cat([s.lo_axis], np.float64), _cat([s.hi_axis], np.float64)
    return SpacePlan(
        lo=lo, hi=hi, logw=np.log(hi - lo), corr=corr,
        g_ptr=np.cumsum([0] + [len(gi) for gi, _, _ in g]).astype(np.int64),
        g_idx=_cat([gi for gi, _, _ in g], np.int64), g_lo=_cat([v for _, v, _ in g], np.float64),
        g_hi=_cat([v for _, _, v in g], np.float64), derived=np.asarray(der, np.float64).reshape(len(der), 11))


def _data_plan(twin):
    """:class:`DataPlan` of one :class:`NumpyLogPosterior`, from its spec and its own plans."""
    s = twin.s
    if s.mode != "chunked":
        _no("no instrument LSF")
    if not twin._chunk_layout_ok() or twin._sel_lsf is None:
        _no("LSF chunks or pixels are not sorted and disjoint")
    wave = np.ascontiguousarray(s.wave_eval, np.float64)
    if np.any(np.diff(wave) < 0):
        _no("wavelengths are not sorted")
    cont = s.continuum
    if cont is not None and not cont.marginal:
        _no("sampled continuum coefficients")
    if cont is not None and twin._col_plan is None:
        _no("no column plan for this continuum")
    n_par, n_eval, n_sel = int(s.n_params), wave.size, s.flux_sel.shape[0]

    # lines
    p = twin._tau_plan or _TauPlan(s)
    kind, i1, i2 = (np.zeros(p.n_lines, np.int64) for _ in range(3))
    bc = np.zeros(p.n_lines)
    L, i1[L], i2[L] = p.thermal[0], p.thermal[1], p.thermal[2]
    L = p.turb_frac[0]
    kind[L], i1[L], i2[L], bc[L] = 1, p.turb_frac[1], p.turb_frac[2], p.turb_frac[3]
    L = p.per_ion[0]
    kind[L], i1[L] = 2, p.per_ion[1]
    L = p.frozen[0]
    kind[L], bc[L] = 3, p.frozen[1]
    consts = list(p.consts)
    off_idx = []
    for off in s.wave_offsets:
        k, val = off.dv_src
        if k == "x":
            off_idx.append(int(val))
        else:
            consts.append(float(val))
            off_idx.append(n_par + len(consts) - 1)
    mask = np.asarray([off.mask for off in s.wave_offsets], bool).reshape(len(s.wave_offsets), n_eval)
    edge = np.flatnonzero(np.any(mask[:, 1:] != mask[:, :-1], axis=0)) + 1 if len(mask) else np.zeros(0, int)
    seg = np.unique(np.concatenate([[0], edge, [n_eval]])).astype(np.int64)

    # model at the likelihood pixels: the twin's own _SelLSF
    sl = twin._sel_lsf
    mb = _Blocks()
    for q0, q1, pos, a0, buf, kern, runs in sl.blocks:
        mb.add(int(q0), int(q1), pos, buf.size, kern,
               [(s0, s1 - s0 - kern.size + 1, r.start, r.stop - r.start, g) for s0, s1, r, g in runs])
    m_q = np.arange(n_eval) if twin._sel_q is None else twin._sel_q
    m_c0 = np.ones(n_eval) if twin._sel_c0 is None else twin._sel_c0

    # continuum columns
    cb = _Blocks()
    pc, dom, locs, Bs, tails, pairs, owner = [], [], [], [], [], [], []
    n_c = n_M = n_Bs = n_loc = n_tail = 0
    if cont is not None:
        sel, K = np.asarray(s.sel_full, np.int64), int(twin._kernels.shape[1])
        h = (K - 1) // 2
        n_c = twin._col_plan.n_c
        for pi, piece in enumerate(cont.pieces):
            es = np.asarray(piece.eval_sel, np.int64)
            if es.size and es[-1] - es[0] + 1 != es.size:
                _no("a continuum piece covers scattered pixels")
            static = all(k == "const" for k, _ in piece.loc_src)
            on_x = all(k == "x" and not s.axis_log[v] for k, v in piece.loc_src)
            if not static and not (on_x and piece.anchor_edges):
                _no("knot locations are partly sampled, on a log axis, or without anchored edges")
            if piece.bc_type not in ("natural", "clamped"):
                _no(f"spline boundary condition {piece.bc_type!r}")
            col0, nk, blocks = twin._col_plan.pieces[pi]
            b0 = len(cb.blk)
            for bl in blocks:
                q = bl.pos[-1] - bl.pos[0] + 1 == bl.pos.size
                if not q:
                    _no("an LSF chunk reads scattered pixels of a continuum piece")
                rows = twin._col_plan.rows[bl.rows]         # likelihood rows, contiguous
                nz = np.flatnonzero(bl.kernel != 0.0)
                if nz.size == 0:
                    continue
                t_lo, t_hi = int(nz[0]), int(nz[-1])
                kern = np.ascontiguousarray(bl.kernel[t_lo:t_hi + 1])
                # output row r reads input m = m_idx - t for nonzero taps t: keep rows that reach [0, n_in)
                keep = (bl.m_idx >= t_lo) & (bl.m_idx < bl.n_in + t_hi)
                if bl.tail is not None and np.any(bl.tail[~keep] != 0.0):
                    _no("edge fill outside the reach of its block")
                if not keep.any():
                    continue
                rows, m_idx = rows[keep], bl.m_idx[keep]
                assert rows[-1] - rows[0] + 1 == rows.size
                brk = np.flatnonzero(np.diff(sel[rows]) > 24)
                runs = []
                for u0, u1 in zip(np.r_[0, brk + 1], np.r_[brk + 1, rows.size]):
                    g = m_idx[u0:u1] - m_idx[u0]
                    nout = int(g[-1]) + 1
                    runs.append((int(m_idx[u0]) - t_lo, nout, int(u0), int(u1 - u0),
                                 None if nout == g.size else g))
                fill = tail = -1
                if bl.fill_pos is not None:
                    fill, tail = int(bl.fill_pos), n_tail
                    tails.append(bl.tail[keep])
                    n_tail += rows.size
                cb.add(int(bl.pos[0]), int(bl.pos[-1]) + 1,
                       None if bl.contiguous else kern.size - 1 + bl.seg_off, bl.n_in + 2 * (kern.size - 1),
                       kern, runs, r0=int(rows[0]), r1=int(rows[-1]) + 1, m0=n_M, fill=fill, tail=tail,
                       col0=col0, nk=nk)
                owner.append(pi)
                n_M += nk * rows.size
            bs, l0 = -1, n_loc
            if static:
                bs = n_Bs
                Bs.append(twin._piece_basis(pi, piece, None).T)
                n_Bs += nk * es.size
            else:
                locs.append([int(v) for _, v in piece.loc_src])
                n_loc += nk - 2
            pc.append((int(es[0]) if es.size else 0, es.size, nk, col0, bs, l0, piece.bc_type == "clamped",
                       b0, len(cb.blk)))
            dom.append((piece.dom_lo, piece.dom_hi))
    c_blk, c_run, c_pos, c_kr, c_g = cb.flat()
    env = np.arange(n_c)
    for p_ in pc:
        env[p_[P_COL0]:p_[P_COL0] + p_[P_NK]] = p_[P_COL0]
    pair_ptr = [0]
    for i in range(len(c_blk)):
        for j in range(i + 1):
            lo, hi = max(c_blk[i, R0], c_blk[j, R0]), min(c_blk[i, R1], c_blk[j, R1])
            if hi > lo:
                pairs.append((j, lo, hi))
                a_, b_ = sorted((int(c_blk[i, COL0]), int(c_blk[j, COL0])))
                env[b_:b_ + c_blk[i if c_blk[i, COL0] == b_ else j, NK]] = np.minimum(
                    env[b_:b_ + c_blk[i if c_blk[i, COL0] == b_ else j, NK]], a_)
        pair_ptr.append(len(pairs))

    W = np.ascontiguousarray(s.inv_var_sel, np.float64)
    if cont is None:
        prec = bmu = np.zeros(0)
        const = float(np.sum(0.5 * np.log(W) - _HALF_LN_2PI))
    else:
        prec = 1.0 / (cont.sigma_c * cont.sigma_c)
        bmu = cont.mu / (cont.sigma_c * cont.sigma_c)
        const = float(-0.5 * np.sum((cont.mu / cont.sigma_c) ** 2) - np.sum(np.log(cont.sigma_c))
                      - n_sel * _HALF_LN_2PI + 0.5 * np.sum(np.log(W)))

    m_blk, m_run, m_pos, m_kr, m_g = mb.flat()
    nk_max = max([q[P_NK] for q in pc], default=0)
    nr_max = max([q[P_NR] for q in pc], default=0)
    size = {W_VALS: n_par + len(consts), W_OPZ: p.z.size, W_SD: p.n_lines, W_A: p.n_lines, W_CF: p.n_lines,
            W_WT: n_eval, W_NU: n_eval, W_TAU: n_eval, W_E: n_eval, W_C: 12 * 256, W_MSEL: n_sel, W_R0: n_sel,
            W_RW: n_sel, W_BUF: max(mb.max_buf, cb.max_buf), W_V: max(mb.max_v, cb.max_v), W_M: n_M,
            W_X: max([q[P_NK] * q[P_NR] for q in pc], default=0), W_TMP: 4 * nr_max,
            W_SPL: 3 * nk_max + nk_max * nk_max, W_NORM: n_c * n_c, W_B: n_c}
    wo = np.cumsum([0] + [size[k] for k in range(len(size))]).astype(np.int64)

    f8, i8 = np.float64, np.int64
    return DataPlan(
        is_log=np.ascontiguousarray(s.axis_log, bool), consts=_cat([consts], f8), nu0=_cat([p.nu0], f8),
        gamma=_cat([p.gamma], f8), fosc=_cat([p.fosc], f8), mass=_cat([p.mass], f8), N_idx=_cat([p.N_idx], i8),
        v_idx=_cat([p.v_idx], i8), z=_cat([p.z], f8), ptr=_cat([p.ptr], i8), b_kind=kind, b_i1=i1, b_i2=i2,
        b_c=bc, wave=wave.copy(), seg=seg, mono=True, off_idx=_cat([off_idx], i8),
        off_mask=np.ascontiguousarray(mask), flux=_cat([s.flux_sel], f8), ivar=W.copy(),
        m_base=_cat([sl.base], f8), m_q=_cat([m_q], i8), m_c0=_cat([m_c0], f8), m_blk=m_blk, m_run=m_run,
        m_pos=m_pos, m_kr=m_kr, m_g=m_g, m_fr=_cat([r for r, _, _ in sl.fills], i8),
        m_fT=_cat([T for _, T, _ in sl.fills], f8), m_fq=_cat([np.full(len(r), q) for r, _, q in sl.fills], i8),
        m_pr=_cat([sl.pt_rows], i8), m_pq=_cat([sl.pt_q], i8), pc=_table(pc, 9),
        pc_dom=np.asarray(dom, f8).reshape(len(dom), 2), loc_idx=_cat(locs, i8),
        Bs=_cat([np.ascontiguousarray(B).ravel() for B in Bs], f8), c_blk=c_blk, c_run=c_run, c_pos=c_pos,
        c_kr=c_kr, c_g=c_g, c_tail=_cat(tails, f8), pair_ptr=np.asarray(pair_ptr, i8), pairs=_table(pairs, 3),
        env=env.astype(i8), prec=_cat([prec], f8), bmu=_cat([bmu], f8), const=const, wo=wo)


# ------------------------------------------------------------------------------- references
class ExactVoigtLogPosterior(NumpyLogPosterior):
    """The NumPy twin with scipy's exact ``wofz``: the reference for ``voigt="table"`` (slow)."""

    def __init__(self, spec, **kw):
        super().__init__(spec, **kw)
        if self._tau_plan is None:
            self._tau_plan = _TauPlan(spec)

    def _absorption(self, x):
        p = self._tau_plan
        opz, sigma_D, a, coef = p.resolve(x)
        return tau_exact(self._wave_tau(x), p.ptr, opz, p.nu0, sigma_D, a, coef)


def make_reference(spec, voigt):
    """The twin that ``BatchLogPosterior(spec, voigt=voigt)`` is compared with: today's code for ``"numba"``,
    today's code with the exact Voigt function for ``"table"``."""
    joint = isinstance(spec, JointFrozenSpec)
    ref = JointNumpyLogPosterior(spec) if joint else NumpyLogPosterior(spec)
    if voigt == "table":
        if not joint:
            return ExactVoigtLogPosterior(spec)
        ref.twins = [ExactVoigtLogPosterior(sk) for sk in spec.specs]
    return ref


def default_voigt():
    """Voigt function of the thread backend: ``TAHR_FASTLIKE_VOIGT`` = ``table`` (default) or ``numba``."""
    mode = os.environ.get("TAHR_FASTLIKE_VOIGT", "auto").lower()
    if mode == "wofz":
        _no("TAHR_FASTLIKE_VOIGT=wofz")
    return "numba" if mode == "numba" else "table"


# ------------------------------------------------------------------------------- the callable
class BatchLogPosterior:
    """``(B, n) -> (B,)`` (or ``(n,) -> float``) log-posterior of a frozen spec, on ``n_threads`` threads.

    ``voigt``: ``"table"`` (:mod:`.voigt_table`), ``"numba"`` (today's :mod:`.voigt`) or None
    (:func:`default_voigt`). ``reference``: the twin for the walkers the kernel hands back, default
    :func:`make_reference`."""

    def __init__(self, spec, n_threads=1, voigt=None, reference=None):
        if not table_available():
            _no("numba or voigt_table.npz is missing")
        self.voigt = voigt or default_voigt()
        if self.voigt not in ("table", "numba"):
            raise ValueError(f"voigt must be 'table' or 'numba'; got {self.voigt!r}")
        if self.voigt == "numba" and not _v.fused_tau_available():
            _no("today's numba Voigt kernel is unavailable")
        import numba
        if "NUMBA_THREADING_LAYER" not in os.environ and numba.config.THREADING_LAYER == "default":
            # no extra library, idle threads sleep (OpenMP's spin on a shared machine) and fork stays safe
            numba.config.THREADING_LAYER = "workqueue"
        self.spec = spec
        self.n_params = int(spec.n_params)
        parts = list(spec.specs) if isinstance(spec, JointFrozenSpec) else [spec]
        if self.voigt == "numba" and any(sk.meta.get("fused_tau") is False for sk in parts):
            _no("today's fused Voigt kernel failed its check on this model")
        self.space = _space_plan(parts[0])
        self.data = [_data_plan(NumpyLogPosterior(sk, fused_tau=False)) for sk in parts]
        self.reference = reference or make_reference(spec, self.voigt)
        self._table = load_table()
        self._old = OldVoigt(_v._EXP_A2N2, _v._A2N2, _v._S1_NUM, _v._S1_DEN)
        self.n_threads = max(1, min(int(n_threads), int(numba.config.NUMBA_NUM_THREADS)))
        self._W = np.zeros((self.n_threads, max(int(D.wo[-1]) for D in self.data) + 16))
        self.n_fallback = 0

    def __call__(self, y):
        import numba
        y = np.asarray(y, np.float64)
        Y = np.ascontiguousarray(np.atleast_2d(y))
        n = Y.shape[0]
        XX, lp, bad = np.empty(Y.shape), np.empty(n), np.zeros(n, np.int64)
        nt = min(self.n_threads, n)
        with _ONE_AT_A_TIME:
            before = numba.get_num_threads()
            numba.set_num_threads(nt)
            try:
                _run_space(Y, self.space, XX, lp, nt)
                for D in self.data:
                    _run_data(XX, D, self._table, self._old, self.voigt == "table", self._W[:nt], lp, bad)
            finally:
                numba.set_num_threads(before)
        for i in np.flatnonzero(bad):
            lp[i] = self.reference(Y[i])
            self.n_fallback += 1
        return float(lp[0]) if y.ndim == 1 else lp

    def stages(self, y):
        """Intermediate results of ONE point, per dataset, for comparison with the reference twin:
        ``absorption`` (exp(-tau) at the eval pixels), ``m0`` (the model at the likelihood pixels without the
        marginalized part), ``M`` (the dense design matrix) and ``loglike``."""
        y = np.asarray(y, np.float64)
        x = np.empty(y.size)
        _to_x(y, self.space, x)
        out = []
        for D in self.data:
            w = np.zeros(int(D.wo[-1]) + 16)
            ll = _loglike(x, D, self._table, self._old, self.voigt == "table", w)
            get = lambda k: w[D.wo[k]:D.wo[k + 1]].copy()  # noqa: B023, E731
            M, flat = np.zeros((D.flux.size, D.prec.size)), get(W_M)
            for b in D.c_blk:
                n = b[R1] - b[R0]
                for k in range(b[NK]):
                    M[b[R0]:b[R1], b[COL0] + k] = flat[b[M0] + k * n:b[M0] + (k + 1) * n]
            out.append({"absorption": get(W_E), "m0": get(W_MSEL), "M": M, "loglike": float(ll)})
        return x, out
