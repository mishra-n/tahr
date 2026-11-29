"""NumPy twin of the tahr log-posterior — fork-safe, single-threaded, exact*.

Replicates ``SamplingProblem.log_posterior_from_y`` operation-for-operation from
a :class:`~tahr.fastlike.spec.FrozenModelSpec`: the sigmoid box + ordered
transforms (with the same 1e-300 log floors), the Voigt forward model
(``scipy.special.wofz`` instead of exojax's rewofz series — see
``fastlike.voigt`` for the accuracy note: the ~1e-5 flux difference is the JAX
side's approximation), the chunked LSF convolution (same clamped slices, pad
fills and tail restores as ``tahr/lsf.py``), the exact marginal continuum
likelihood, and the prior corrections.

With numba, every line's optical depth is ONE fused kernel call per evaluation
(``fastlike.voigt.tau_fused``; the per-absorber path stays as the reference/fallback).

(*) exact up to (a) wofz-vs-rewofz — measured |Δ log-posterior| ~0.1 on a
22-parameter multi-ion fit, far below posterior width; (b) sigmoid-inverse clipping
within ~1e-9 of a hard bound. Both are asserted and attributed in
``tahr/tests/test_fastlike.py``.

This module MUST NOT import jax or tahr (enforced by a subprocess test) — that
is the whole point: plain fork ``multiprocessing`` workers with one thread each.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit

from ._constants import C_AS, C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI, THERMAL_B_COEF
from .broadening_prior import derived_log_prior
from .spec import FrozenModelSpec, JointFrozenSpec
from .voigt import fused_tau_available, tau_fused, voigt_H

__all__ = ["NumpyLogPosterior", "JointNumpyLogPosterior", "make_log_posterior"]

_TINY = 1e-300
_LN10 = float(np.log(10.0))
_HALF_LN_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _sep_positions_np(p, lo, hi):
    """Mirror of the JAX side's minimum-gap projection (1e-3 x domain) that
    guards the collapsed-knot corner. Identity for all sane states."""
    d = 1e-3 * (hi - lo)
    n = p.shape[0]
    i = np.arange(n, dtype=p.dtype)
    p0 = np.clip(p, lo + d, hi - d)
    p1 = np.maximum.accumulate(p0 - i * d) + i * d
    return np.minimum(p1, hi - d * (n - i))


def _np_cubic_spline_eval(x_query, x_knots, y_knots, bc_type):
    """NumPy mirror of tahr.continuum._cubic_spline_eval (natural/clamped)."""
    n = x_knots.shape[0]
    h = np.diff(x_knots)
    if n == 2:
        M = np.zeros(2)
    elif bc_type == "natural":
        n_int = n - 2
        A = np.diag(2.0 * (h[:-1] + h[1:]))
        if n_int >= 2:
            off = h[1:-1]
            idx = np.arange(n_int - 1)
            A[idx + 1, idx] = off
            A[idx, idx + 1] = off
        rhs = 6.0 * ((y_knots[2:] - y_knots[1:-1]) / h[1:]
                     - (y_knots[1:-1] - y_knots[:-2]) / h[:-1])
        M = np.concatenate([[0.0], np.linalg.solve(A, rhs), [0.0]])
    else:                                            # clamped
        A = np.diag(np.concatenate([[2.0 * h[0]], 2.0 * (h[:-1] + h[1:]),
                                    [2.0 * h[-1]]]))
        idx = np.arange(n - 1)
        A[idx, idx + 1] = h
        A[idx + 1, idx] = h
        rhs = np.concatenate([
            [6.0 * (y_knots[1] - y_knots[0]) / h[0]],
            6.0 * ((y_knots[2:] - y_knots[1:-1]) / h[1:]
                   - (y_knots[1:-1] - y_knots[:-2]) / h[:-1]),
            [-6.0 * (y_knots[-1] - y_knots[-2]) / h[-1]],
        ])
        M = np.linalg.solve(A, rhs)

    idx = np.clip(np.searchsorted(x_knots, x_query, side="right") - 1, 0, n - 2)
    x_lo, x_hi = x_knots[idx], x_knots[idx + 1]
    h_seg = x_hi - x_lo
    t = (x_query - x_lo) / h_seg
    omt = 1.0 - t
    h2_6 = h_seg * h_seg / 6.0
    return (omt * y_knots[idx] + t * y_knots[idx + 1]
            + (omt**3 - omt) * M[idx] * h2_6
            + (t**3 - t) * M[idx + 1] * h2_6)


class _BasisGroup:
    """Continuum pieces whose spline basis is evaluated together (:meth:`NumpyLogPosterior.
    _bases`): anchored edges, EVERY interior location sampled on a linear axis, and the
    same knot count and boundary condition. ``loc_idx`` (n_g, n_int) are the location
    entries of x; ``wq`` the pieces' eval-pixel wavelengths concatenated (``offs``)."""

    __slots__ = ("pis", "n_k", "bc", "loc_idx", "lo", "hi", "d", "lo_d", "hi_d", "fi",
                 "cap", "wq", "owner", "ar", "offs", "E")

    def __init__(self, pis, pieces, loc_idx, wave_eval):
        self.pis = tuple(pis)
        p0 = pieces[pis[0]]
        n_int = loc_idx.shape[1]
        self.n_k, self.bc = n_int + 2, str(p0.bc_type)
        self.loc_idx = loc_idx
        self.lo = np.array([pieces[pi].dom_lo for pi in pis], np.float64)
        self.hi = np.array([pieces[pi].dom_hi for pi in pis], np.float64)
        # _sep_positions_np, row-wise: identical elementwise operations
        self.d = (1e-3 * (self.hi - self.lo))[:, None]
        self.lo_d = self.lo[:, None] + self.d
        self.hi_d = self.hi[:, None] - self.d
        i = np.arange(n_int, dtype=np.float64)[None, :]
        self.fi = i
        self.cap = self.hi[:, None] - self.d * (n_int - i)
        sizes = [pieces[pi].eval_sel.shape[0] for pi in pis]
        self.offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.wq = np.concatenate([wave_eval[pieces[pi].eval_sel] for pi in pis])
        self.owner = np.repeat(np.arange(len(pis)), sizes)
        self.ar = np.arange(self.wq.shape[0])
        self.E = np.eye(self.n_k)

    def knots(self, x):
        """(n_g, n_k) knots: anchors + the min-gap projection of the sampled interior."""
        p0 = np.clip(x[self.loc_idx], self.lo_d, self.hi_d)
        p1 = np.maximum.accumulate(p0 - self.fi * self.d, axis=1) + self.fi * self.d
        interior = np.minimum(p1, self.cap)
        return np.concatenate([self.lo[:, None], interior, self.hi[:, None]], axis=1)

    def basis(self, x):
        """(sum of piece rows, n_k): every piece's cardinal-spline basis at its rows,
        BITWISE equal to ``_np_cubic_spline_eval(wave, knots, e_k, bc)`` per column k
        (same expressions, same per-column LAPACK solves, batched)."""
        K = self.knots(x)
        n, E = self.n_k, self.E
        h = np.diff(K, axis=1)                                  # (n_g, n - 1)
        n_g = K.shape[0]
        if n == 2:
            Mf = np.zeros((n_g, 2, 2))
        elif self.bc == "natural":
            m = n - 2
            A = np.zeros((n_g, m, m))
            ii = np.arange(m)
            A[:, ii, ii] = 2.0 * (h[:, :-1] + h[:, 1:])
            if m >= 2:
                jj = np.arange(m - 1)
                A[:, jj + 1, jj] = h[:, 1:-1]
                A[:, jj, jj + 1] = h[:, 1:-1]
            rhs = 6.0 * ((E[2:] - E[1:-1])[None] / h[:, 1:, None]
                         - (E[1:-1] - E[:-2])[None] / h[:, :-1, None])
            Mf = np.zeros((n_g, n, n))
            Mf[:, 1:-1] = _solve_columns(A, rhs)
        else:                                                   # clamped
            A = np.zeros((n_g, n, n))
            ii = np.arange(n)
            A[:, ii, ii] = np.concatenate([2.0 * h[:, :1], 2.0 * (h[:, :-1] + h[:, 1:]),
                                           2.0 * h[:, -1:]], axis=1)
            jj = np.arange(n - 1)
            A[:, jj, jj + 1] = h
            A[:, jj + 1, jj] = h
            rhs = np.concatenate([
                6.0 * (E[1] - E[0])[None, None, :] / h[:, :1, None],
                6.0 * ((E[2:] - E[1:-1])[None] / h[:, 1:, None]
                       - (E[1:-1] - E[:-2])[None] / h[:, :-1, None]),
                -6.0 * (E[-1] - E[-2])[None, None, :] / h[:, -1:, None],
            ], axis=1)
            Mf = _solve_columns(A, rhs)
        own, ar = self.owner, self.ar
        Kr = K[own]                                             # each row's own knots
        xq = np.minimum(np.maximum(self.wq, Kr[:, 0]), Kr[:, -1])    # == np.clip
        idx = (Kr <= xq[:, None]).sum(axis=1) - 1               # == searchsorted(right) - 1
        np.clip(idx, 0, n - 2, out=idx)
        x_lo = Kr[ar, idx]
        h_seg = Kr[ar, idx + 1] - x_lo
        t = (xq - x_lo) / h_seg
        omt = 1.0 - t
        h2_6 = (h_seg * h_seg / 6.0)[:, None]
        B = np.zeros((xq.shape[0], n))
        B[ar, idx] = omt                    # == omt * e_k[idx] + t * e_k[idx + 1] exactly
        B[ar, idx + 1] = t
        B += (omt**3 - omt)[:, None] * Mf[own, idx] * h2_6
        B += (t**3 - t)[:, None] * Mf[own, idx + 1] * h2_6
        return B


def _solve_columns(A, rhs):
    """(n_g, m, m) x (n_g, m, n_k) -> (n_g, m, n_k), one VECTOR-right-hand-side solve per
    (piece, column): the very LAPACK call the per-column reference makes, so bit-equal."""
    n_g, m, n_k = rhs.shape
    Ab = np.broadcast_to(A[:, None], (n_g, n_k, m, m))
    sol = np.linalg.solve(Ab, np.swapaxes(rhs, 1, 2)[..., None])[..., 0]
    return np.swapaxes(sol, 1, 2)


class _TauPlan:
    """Flat per-line index arrays for the fused optical depth (:func:`.voigt.tau_fused`).

    Resolves every absorber's N / v / b with a handful of numpy operations instead of
    the per-absorber Python loop of :meth:`NumpyLogPosterior._absorption`, with the
    SAME per-element expressions (asserted bitwise in the tests): ``10 ** x`` on the
    log axes as Python-float powers (numpy's vectorized power differs from its scalar
    one by 1 ulp), then the broadening kinds' formulas of ``_b_per_line``."""

    def __init__(self, spec):
        s = spec
        n_par = int(s.n_params)
        consts = []

        def idx(src):                       # value slot: x entry, or a frozen constant
            kind, val = src
            if kind == "x":
                return int(val)
            consts.append(float(val))
            return n_par + len(consts) - 1

        lam0, gam, fosc, mass, N_idx, v_idx, z, ptr = [], [], [], [], [], [], [], [0]
        groups = {"thermal": ([], [], []), "turb_frac": ([], [], [], []),
                  "per_ion_total": ([], []), "frozen": ([], [])}
        for ab in s.absorbers:
            nl = int(ab.lam0_aa.size)
            L = np.arange(ptr[-1], ptr[-1] + nl)
            lam0.append(ab.lam0_aa)
            gam.append(ab.gamma_hz)
            fosc.append(ab.fosc)
            mass.append(ab.mass_amu)
            N_idx.append(np.asarray([idx(sc) for sc in ab.N_src], np.int64)[ab.ion_idx])
            v_idx.append(idx(ab.v_src))
            z.append(float(ab.z))
            ptr.append(ptr[-1] + nl)
            br, kind = ab.broadening, ab.broadening_kind
            if kind == "thermal":
                g = groups["thermal"]
                g[0].append(L)
                g[1].append(np.full(nl, idx(br["T_src"])))
                g[2].append(np.full(nl, idx(br["b_other_src"])))
            elif kind == "grouped_thermal":
                g = groups["thermal"]
                T_g = np.asarray([idx(sc) for sc in br["T_srcs"]], np.int64)
                g[0].append(L)
                g[1].append(T_g[np.asarray(br["ion_to_group"])][ab.ion_idx])
                g[2].append(np.full(nl, idx(br["b_other_src"])))
            elif kind == "turb_frac":
                g = groups["turb_frac"]
                g[0].append(L)
                g[1].append(np.full(nl, idx(br["b_ref_src"])))
                g[2].append(np.full(nl, idx(br["f_turb_src"])))
                g[3].append(np.full(nl, float(br["ref_mass_amu"])))
            elif kind == "per_ion_total":
                g = groups["per_ion_total"]
                g[0].append(L)
                g[1].append(np.asarray([idx(sc) for sc in br["b_src"]], np.int64)[ab.ion_idx])
            elif kind == "frozen":
                g = groups["frozen"]
                g[0].append(L)
                g[1].append(np.full(nl, float(br["b_kms"])))
            else:
                raise ValueError(f"unsupported broadening kind {kind!r}")

        def cat(xs, dt=np.int64):
            return np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)

        self.lam0, self.gamma = cat(lam0, np.float64), cat(gam, np.float64)
        self.fosc, self.mass = cat(fosc, np.float64), cat(mass, np.float64)
        self.nu0 = C_AS / self.lam0
        self.N_idx, self.v_idx = cat(N_idx), np.asarray(v_idx, np.int64)
        self.z = np.asarray(z, np.float64)
        self.ptr = np.asarray(ptr, np.int64)
        self.n_lines = int(self.ptr[-1])
        self.thermal = tuple(cat(v) for v in groups["thermal"])
        tf = groups["turb_frac"]
        self.turb_frac = (cat(tf[0]), cat(tf[1]), cat(tf[2]), cat(tf[3], np.float64))
        self.per_ion = tuple(cat(v) for v in groups["per_ion_total"])
        fr = groups["frozen"]
        self.frozen = (cat(fr[0]), cat(fr[1], np.float64))
        self.consts = np.asarray(consts, np.float64)
        self.log_idx = np.flatnonzero(np.asarray(s.axis_log, bool))

    def resolve(self, x):
        """``(opz (n_abs,), sigma_D, a, coef)`` per line at sampling-axis point ``x``."""
        phys = np.array(x, np.float64)
        if self.log_idx.size:
            phys[self.log_idx] = [10.0 ** xi for xi in phys[self.log_idx].tolist()]
        vals = np.concatenate([phys, self.consts])
        opz = (1.0 + self.z) * (1.0 + vals[self.v_idx] / C_KMS)
        b = np.empty(self.n_lines)
        L, Ti, Bi = self.thermal
        if L.size:
            b_th = THERMAL_B_COEF * np.sqrt(vals[Ti] / self.mass[L])
            b_o = vals[Bi]
            b[L] = np.sqrt(b_th * b_th + b_o * b_o)
        L, Ri, Fi, m_ref = self.turb_frac
        if L.size:
            f = vals[Fi]
            b[L] = vals[Ri] * np.sqrt(f + (1.0 - f) * m_ref / self.mass[L])
        L, Bi = self.per_ion
        if L.size:
            b[L] = vals[Bi]
        L, b_k = self.frozen
        if L.size:
            b[L] = b_k
        sigma_D = b * self.nu0 / C_KMS
        a = self.gamma / (4.0 * np.pi * sigma_D)
        coef = vals[self.N_idx] * PREFACTOR_TAU_CM2_HZ * self.fosc / (SQRT_PI * sigma_D)
        return opz, sigma_D, a, coef


class _ConvBlock:
    """One (continuum piece, LSF chunk) pair of the restricted column plan.

    The piece's eval rows ``pos`` (pixels ``a + seg_off``, all inside the chunk's
    ``[start, stop)``) are scattered into a dense segment ``[a, a + n_in)``; its
    'full' convolution with the chunk kernel, read at ``m_idx = p - a + h``, is the
    chunk's response at output pixel ``p``. ``rows`` are those outputs' positions in
    the plan's compact row set. ``fill_pos``/``tail`` carry the edge-mode fill term
    (``None`` unless pad_mode is "edge" AND the chunk's last pixel is a piece row)."""

    __slots__ = ("pos", "contiguous", "seg_off", "n_in", "kernel", "rows", "m_idx",
                 "fill_pos", "tail")

    def __init__(self, pos, seg_off, n_in, kernel, rows, m_idx, fill_pos, tail):
        self.pos = pos
        self.contiguous = bool(np.array_equal(seg_off, np.arange(n_in)))
        self.seg_off = seg_off
        self.n_in = n_in
        self.kernel = kernel
        self.rows = rows
        self.m_idx = m_idx
        self.fill_pos = fill_pos
        self.tail = tail


class _ColumnPlan:
    """Static geometry of the marginal design matrix on the chunked LSF path.

    ``rows`` indexes ``sel_full`` (the likelihood pixels) and lists every row ANY
    column can be nonzero on; the matrix is built compactly on those rows only (all
    other rows of M are exactly zero, so they drop out of MᵀWM and MᵀW r0).
    ``pieces[pi] = (col0, n_cols, blocks)``: the piece's columns
    ``col0 .. col0 + n_cols`` and one :class:`_ConvBlock` per chunk it reaches."""

    __slots__ = ("rows", "n_c", "pieces")

    def __init__(self, rows, n_c, pieces):
        self.rows = rows
        self.n_c = n_c
        self.pieces = pieces


class _SelLSF:
    """The chunked LSF of the model, evaluated only at the likelihood rows.

    The input the twin convolves is a STATIC full-grid vector ``f_s`` (1.0 off the
    eval pixels; also 0.0 where the marginal path's ``c0`` is 0) except at a static
    pixel set Q, where it is ``f_s + d``. For sorted, disjoint chunks (the column
    plan's precondition) the operator is affine with a STATIC offset, so

        LSF(f_s + scatter_Q(d))[sel] = LSF(f_s)[sel] + R(d),

    ``LSF(f_s)[sel]`` precomputed once with :meth:`NumpyLogPosterior._lsf_apply`, and
    ``R`` the in-chunk linear response: for chunk ``c`` and output pixel ``p``,
    ``sum_t k_c[t] d[p + h - t]`` over the kernel's NONZERO taps and the Q pixels inside
    the chunk (a 'valid' convolution of a zero-padded dense Q segment over runs of
    likelihood rows), plus in "edge" mode ``T_c(i) d[stop - 1]`` when the chunk's last
    pixel is in Q (the fill: ``T_c(i) = sum_{chunk_len <= j < max_chunk_len}
    k_c[i + h - j]``; in "constant" mode the 1.0 fill is part of ``LSF(f_s)``), plus
    pass-through for a Q pixel that is a likelihood row in no chunk. Only rows within
    the nonzero reach of Q are touched; the rest keep the static value. Equal to the
    full operator to rounding (it adds ``R(d)`` to ``LSF(f_s)`` instead of convolving
    ``f_s + d``); checked once per spec at freeze time
    (:meth:`NumpyLogPosterior.check_sel_lsf`)."""

    def __init__(self, twin, q_pix, f_s, merge_gap=24):
        s = twin.s
        kernels = twin._kernels
        sel = np.asarray(s.sel_full, np.int64)
        q_pix = np.asarray(q_pix, np.int64)
        n, L = int(s.n_wave), int(s.max_chunk_len)
        K = int(kernels.shape[1])
        h = (K - 1) // 2
        edge = s.pad_mode == "edge"
        starts = np.asarray(s.chunk_starts, np.int64)
        stops = np.asarray(s.chunk_stops, np.int64)
        self.base = np.ascontiguousarray(twin._lsf_apply(f_s)[sel])
        self.n_q = int(q_pix.shape[0])

        cid = np.full(n, -1, np.int64)
        for c in range(starts.shape[0]):
            cid[starts[c]:stops[c]] = c
        q_out = np.flatnonzero(cid[q_pix] < 0)          # Q pixels in no chunk
        r = np.searchsorted(sel, q_pix[q_out])
        hit = (r < sel.shape[0]) & (sel[np.minimum(r, sel.shape[0] - 1)] == q_pix[q_out])
        self.pt_rows, self.pt_q = r[hit], q_out[hit]

        self.blocks, self.fills = [], []
        for c in range(starts.shape[0]):
            st, sp = int(starts[c]), int(stops[c])
            q0, q1 = (int(v) for v in np.searchsorted(q_pix, [st, sp]))
            if q1 <= q0:
                continue
            k = kernels[c]
            nz = np.flatnonzero(k != 0.0)
            if nz.size == 0:
                continue
            if edge and int(q_pix[q1 - 1]) == sp - 1:
                rr = np.arange(*np.searchsorted(sel, [st, sp]))
                T = np.zeros(rr.shape[0])
                for j, ii in enumerate(sel[rr] - st):
                    t_lo = max(0, int(ii) + h - L + 1)
                    t_hi = min(K - 1, int(ii) + h - (sp - st))
                    if t_hi >= t_lo:
                        T[j] = float(np.sum(k[t_lo:t_hi + 1]))
                keep = T != 0.0
                if np.any(keep):
                    self.fills.append((rr[keep], T[keep], q1 - 1))
            t_lo, t_hi = int(nz[0]), int(nz[-1])
            kern = np.ascontiguousarray(k[t_lo:t_hi + 1])
            Kp = kern.shape[0]
            a, b = int(q_pix[q0]), int(q_pix[q1 - 1]) + 1
            # rows p whose nonzero reach [p + h - t_hi, p + h - t_lo] meets [a, b)
            lo, hi = max(st, a - h + t_lo), min(sp, b - h + t_hi)
            r_lo, r_hi = (int(v) for v in np.searchsorted(sel, [lo, hi]))
            if r_hi <= r_lo:
                continue
            rows = np.arange(r_lo, r_hi, dtype=np.int64)
            p = sel[rows]
            # buffer = zeros(Kp - 1) ++ dense Q segment [a, b) ++ zeros(Kp - 1); the
            # 'valid' output 0 of a run starting at pixel p0 reads buffer[p0 - a + h - t_lo:]
            brk = np.flatnonzero(np.diff(p) > merge_gap)
            runs = []
            for u0, u1 in zip(np.r_[0, brk + 1], np.r_[brk + 1, p.shape[0]]):
                p0, p1 = int(p[u0]), int(p[u1 - 1]) + 1
                s0 = p0 - a + h - t_lo
                g = p[u0:u1] - p0
                runs.append((s0, s0 + (p1 - p0) + Kp - 1,
                             slice(int(rows[u0]), int(rows[u1 - 1]) + 1),
                             None if g.shape[0] == p1 - p0 else g))
            off = q_pix[q0:q1] - a
            self.blocks.append((q0, q1, None if off[-1] == q1 - q0 - 1 else Kp - 1 + off,
                                Kp - 1, np.zeros(b - a + 2 * (Kp - 1)), kern, tuple(runs)))

    def __call__(self, d):
        """``d`` (len(Q),): the input minus ``f_s`` at Q. Returns the LSF at the rows."""
        out = self.base.copy()
        for q0, q1, pos, a0, buf, kern, runs in self.blocks:
            if pos is None:
                buf[a0:a0 + q1 - q0] = d[q0:q1]
            else:
                buf[pos] = d[q0:q1]
            for s0, s1, rsl, g in runs:
                v = np.convolve(buf[s0:s1], kern, mode="valid")
                out[rsl] += v if g is None else v[g]
        for rows, T, ql in self.fills:
            out[rows] += T * d[ql]
        if self.pt_rows.shape[0]:
            out[self.pt_rows] += d[self.pt_q]
        return out


class NumpyLogPosterior:
    """Callable ``(n,) -> float`` and ``(B, n) -> (B,)`` log-posterior.

    ``restrict_columns`` builds the marginalized-continuum design matrix from each
    column's own support (:meth:`_build_column_plan`); False keeps the full-grid
    reference path (:meth:`_marginal_columns_full`), which the plan is tested against
    and which remains the fallback for chunk layouts the plan does not cover. None
    (default) follows ``spec.meta["restrict_columns"]`` (True when absent): the
    freeze-time self-check (:meth:`check_column_plan`, run by
    ``tahr.mcmc.backends.freeze_model_spec``) sets it False on a mismatch, so every twin
    built from that spec -- pool workers included -- takes the full-grid path.

    ``fused_tau`` evaluates every line's optical depth in one numba call
    (:func:`.voigt.tau_fused`) instead of :meth:`_absorption_reference`. None (default)
    = on when :func:`.voigt.fused_tau_available` (numba backend, kernel self-check
    passed) unless ``spec.meta["fused_tau"]`` is False (set by the freeze-time check
    in ``freeze_model_spec`` on a mismatch); True requires it.

    ``sel_lsf`` evaluates the LSF of the model (m0 on the marginal path, the whole
    model on the fixed-continuum and sampled-coefficient paths) only at the likelihood
    rows (:class:`_SelLSF`) instead of the full chunked operator. None (default)
    follows ``spec.meta["sel_lsf"]`` (True when absent; the freeze-time
    :meth:`check_sel_lsf` sets it False on a mismatch); it applies to sorted, disjoint
    chunks only, like the column plan.

    ``batched_basis`` evaluates the spline basis of every group of like-shaped pieces
    with sampled knot locations in one batch (:class:`_BasisGroup`, bit-identical to
    the per-piece, per-column :meth:`_piece_basis`). None (default) follows
    ``spec.meta["batched_basis"]`` (True when absent).
    """

    def __init__(self, spec: FrozenModelSpec, *, restrict_columns: bool | None = None,
                 fused_tau: bool | None = None, sel_lsf: bool | None = None,
                 batched_basis: bool | None = None):
        self.s = spec
        self._basis_cache: dict = {}     # per-piece basis when locations frozen
        # normalize kernels once (JAX renormalizes per call; sums are static)
        if spec.kernels is not None:
            ks = np.asarray(spec.kernels, np.float64).copy()
            sums = ks.sum(axis=1)
            good = sums > 0
            ks[good] /= sums[good, None]
            self._kernels = ks
        else:
            self._kernels = None
        if restrict_columns is None:
            restrict_columns = bool(spec.meta.get("restrict_columns", True))
        self._col_plan = self._build_column_plan() if restrict_columns else None
        if fused_tau is None:
            fused_tau = bool(spec.meta.get("fused_tau", True)) and fused_tau_available()
        elif fused_tau and not fused_tau_available():
            raise ValueError("fused_tau=True but the fused kernel is unavailable (numba "
                             "missing, TAHR_FASTLIKE_VOIGT=wofz, or its self-check failed)")
        self._tau_plan = _TauPlan(spec) if fused_tau else None
        if self._tau_plan is not None:
            w = np.asarray(spec.wave_eval, np.float64)
            # the bisection needs non-decreasing wavelengths; offsets are re-checked per call
            self._wave_monotone = bool(np.all(w[1:] >= w[:-1]))
        if sel_lsf is None:
            sel_lsf = bool(spec.meta.get("sel_lsf", True))
        self._sel_lsf = self._build_sel_lsf() if sel_lsf else None
        if batched_basis is None:
            batched_basis = bool(spec.meta.get("batched_basis", True))
        self._basis_groups = self._build_basis_groups() if batched_basis else None

    # ------------------------------------------------------------------ public
    def __call__(self, y):
        y = np.asarray(y, np.float64)
        if y.ndim == 1:
            return self._one(y)
        return np.array([self._one(row) for row in y], np.float64)

    # ------------------------------------------------------- transforms (y->x)
    def _y_to_x_and_logjac(self, y):
        s = self.s
        sig = expit(y)
        x = s.lo_axis + (s.hi_axis - s.lo_axis) * sig
        with np.errstate(divide="ignore"):
            # mirror axis.log_jacobian_y_to_x: UNfloored (can be -inf; the
            # floored group terms below keep the combination finite)
            lj = float(np.sum(np.log(s.hi_axis - s.lo_axis)
                              + np.log(sig) + np.log1p(-sig)))
        for gi, lo_g, hi_g in s.ordered_groups:
            yg = y[gi]
            zg = expit(yg)
            plain = float(np.sum(np.log(hi_g - lo_g)
                                 + np.log(np.maximum(zg, _TINY))
                                 + np.log(np.maximum(1.0 - zg, _TINY))))
            prev = lo_g
            xs = np.empty(len(gi))
            ordered = 0.0
            for j, z in enumerate(zg):
                ordered += (np.log(max(hi_g - prev, _TINY))
                            + np.log(max(z, _TINY))
                            + np.log(max(1.0 - z, _TINY)))
                prev = prev + (hi_g - prev) * z
                xs[j] = prev
            x[gi] = xs
            lj = lj - plain + ordered
        return x, lj

    def _prior_correction(self, x):
        s = self.s
        lin_on_log = np.where(s.axis_log & ~s.prior_log, _LN10 * x, 0.0)
        log_on_lin = np.where(~s.axis_log & s.prior_log,
                              -np.log(np.abs(x) + _TINY), 0.0)
        return float(np.sum(lin_on_log) + np.sum(log_on_lin))

    def _derived_prior(self, x):
        """Priors on the derived (T, b_NT); -inf outside their rectangle."""
        if not self.s.derived_broadening:
            return 0.0
        return float(derived_log_prior(self.s.derived_broadening, x, np))

    # -------------------------------------------------------------- absorption
    def _param(self, src, x):
        kind, val = src
        if kind == "x":
            xi = x[val]
            return 10.0 ** xi if self.s.axis_log[val] else xi
        return val                                   # frozen physical value

    def _b_per_line(self, ab, x):
        br = ab.broadening
        if ab.broadening_kind == "thermal":
            T = self._param(br["T_src"], x)
            b_o = self._param(br["b_other_src"], x)
            b_th = THERMAL_B_COEF * np.sqrt(T / ab.mass_amu)
            return np.sqrt(b_th * b_th + b_o * b_o)
        if ab.broadening_kind == "grouped_thermal":
            # mirrors tahr.broadening.GroupedThermalBroadening.b_per_line: one T per ion group,
            # a shared non-thermal b_other
            T_grp = np.array([self._param(sc, x) for sc in br["T_srcs"]])
            T = T_grp[br["ion_to_group"]][ab.ion_idx]
            b_o = self._param(br["b_other_src"], x)
            b_th = THERMAL_B_COEF * np.sqrt(T / ab.mass_amu)
            return np.sqrt(b_th * b_th + b_o * b_o)
        if ab.broadening_kind == "turb_frac":
            b_ref = self._param(br["b_ref_src"], x)
            f = self._param(br["f_turb_src"], x)
            return b_ref * np.sqrt(f + (1.0 - f) * br["ref_mass_amu"] / ab.mass_amu)
        if ab.broadening_kind == "per_ion_total":
            b_ion = np.array([self._param(sc, x) for sc in br["b_src"]])
            return b_ion[ab.ion_idx]
        if ab.broadening_kind == "frozen":
            return np.full(ab.mass_amu.shape, br["b_kms"])
        raise ValueError(f"unsupported broadening kind {ab.broadening_kind!r}")

    def _wave_tau(self, x):
        """Observed wavelengths as seen by the OPTICAL DEPTH only.

        Mirrors ``tahr.waveoffset.apply_wave_offsets`` + ``tahr/pipeline.py``:
        ``lambda_tau = lambda * prod_j (1 + dv_j/c)`` inside each offset's range,
        unchanged outside, offsets composing multiplicatively. The continuum and
        the LSF deliberately keep using the UNSHIFTED ``wave_eval``, exactly as on
        the JAX side — shifting them here would silently diverge from the model
        this twin exists to mirror.
        """
        s = self.s
        if not s.wave_offsets:
            return s.wave_eval
        factor = np.ones(s.wave_eval.shape[0])
        for off in s.wave_offsets:
            dv = self._param(off.dv_src, x)
            factor[off.mask] *= 1.0 + dv / C_KMS
        return s.wave_eval * factor

    def _absorption(self, x):
        """exp(-tau) at the eval pixels."""
        if self._tau_plan is None:
            return self._absorption_reference(x)
        wave_tau = self._wave_tau(x)
        mono = self._wave_monotone
        if mono and self.s.wave_offsets:
            mono = bool(np.all(wave_tau[1:] >= wave_tau[:-1]))
        p = self._tau_plan
        opz, sigma_D, a, coef = p.resolve(x)
        return tau_fused(wave_tau, p.ptr, opz, p.nu0, sigma_D, a, coef, mono)

    def _absorption_reference(self, x):
        """The per-absorber (n_px x n_lines) path: the reference for the fused kernel and
        the path without numba / with TAHR_FASTLIKE_VOIGT=wofz."""
        s = self.s
        wave_tau = self._wave_tau(x)
        tau = np.zeros(s.wave_eval.shape[0])
        for ab in s.absorbers:
            v = self._param(ab.v_src, x)
            N_ion = np.array([self._param(sc, x) for sc in ab.N_src])
            b_line = self._b_per_line(ab, x)
            opz = (1.0 + ab.z) * (1.0 + v / C_KMS)
            nu_rest = C_AS / (wave_tau / opz)
            nu0 = C_AS / ab.lam0_aa
            sigma_D = b_line * nu0 / C_KMS
            a = ab.gamma_hz / (4.0 * np.pi * sigma_D)
            u = (nu_rest[:, None] - nu0[None, :]) / sigma_D[None, :]
            H = voigt_H(a[None, :], u)
            tau += (N_ion[ab.ion_idx][None, :] * PREFACTOR_TAU_CM2_HZ
                    * ab.fosc[None, :] / (SQRT_PI * sigma_D[None, :]) * H).sum(axis=1)
        return np.exp(-tau)

    # --------------------------------------------------------------- continuum
    def _piece_knots(self, piece, x):
        interior = np.array([self._param(src, x) for src in piece.loc_src])
        # Mirror the JAX side EXACTLY: `problem.py::_build_model` applies the
        # minimum-gap projection only to SAMPLED location groups, because it
        # exists to tame the ordered-transform's collapsed-knot corner. Frozen
        # locations (e.g. an LM fit's, which routinely sit closer than the
        # 1e-3·domain gap) are used verbatim there, so projecting them here would
        # make the twin evaluate a different spline than the model it mirrors: a
        # ~2 nat log-posterior mismatch on a fitted multi-ion model, invisible on
        # an unfitted pipeline with evenly spaced knots (which agrees to 1e-13).
        if any(kind == "x" for kind, _ in piece.loc_src):
            interior = _sep_positions_np(interior, piece.dom_lo, piece.dom_hi)
        if piece.anchor_edges:
            return np.concatenate([[piece.dom_lo], interior, [piece.dom_hi]])
        return interior

    def _piece_basis(self, pi, piece, x):
        static = all(kind == "const" for kind, _ in piece.loc_src)
        if static and pi in self._basis_cache:
            return self._basis_cache[pi]
        knots = self._piece_knots(piece, x)
        wave_p = self.s.wave_eval[piece.eval_sel]
        safe = np.clip(wave_p, knots[0], knots[-1])
        n_k = knots.shape[0]
        B = np.empty((wave_p.shape[0], n_k))
        for k in range(n_k):
            e_k = np.zeros(n_k)
            e_k[k] = 1.0
            B[:, k] = _np_cubic_spline_eval(safe, knots, e_k, piece.bc_type)
        if static:
            self._basis_cache[pi] = B
        return B

    def _build_basis_groups(self):
        """:class:`_BasisGroup` per (knot count, bc_type) over the pieces whose interior
        knot locations are ALL sampled on linear axes and whose edges are anchored; every
        other piece (frozen locations: cached once; mixed; unanchored) keeps
        :meth:`_piece_basis`. None without a continuum."""
        cont = self.s.continuum
        if cont is None:
            return None
        axis_log = np.asarray(self.s.axis_log, bool)
        keyed = {}
        for pi, piece in enumerate(cont.pieces):
            locs = piece.loc_src
            if (piece.anchor_edges and len(locs) > 0
                    and all(kind == "x" and not axis_log[val] for kind, val in locs)):
                keyed.setdefault((len(locs), str(piece.bc_type)), []).append(pi)
        groups = []
        for pis in keyed.values():
            loc_idx = np.asarray([[int(v) for _, v in cont.pieces[pi].loc_src]
                                  for pi in pis], np.int64)
            groups.append(_BasisGroup(pis, cont.pieces, loc_idx,
                                      np.asarray(self.s.wave_eval, np.float64)))
        return tuple(groups)

    def _bases(self, x, need=None):
        """Each piece's basis at its eval rows, ``[(n_piece_eval, n_k) | None, ...]``;
        ``need`` (per piece, optional) skips pieces nobody reads (a batched group still
        evaluates all of its pieces in one go)."""
        pieces = self.s.continuum.pieces
        out = [None] * len(pieces)
        for g in self._basis_groups or ():
            B = g.basis(x)
            for j, pi in enumerate(g.pis):
                out[pi] = B[g.offs[j]:g.offs[j + 1]]
        for pi, p in enumerate(pieces):
            if out[pi] is None and (need is None or need[pi]):
                out[pi] = self._piece_basis(pi, p, x)
        return out

    def _continuum_parts(self, x):
        """(c0_eval, B (n_eval, n_c), per-column piece index) at the current x."""
        cont = self.s.continuum
        n_eval = self.s.wave_eval.shape[0]
        blocks, col_piece = [], []
        for pi, (piece, Bp) in enumerate(zip(cont.pieces, self._bases(x))):
            full = np.zeros((n_eval, Bp.shape[1]))
            full[piece.eval_sel, :] = Bp
            blocks.append(full)
            col_piece += [pi] * Bp.shape[1]
        B = (np.concatenate(blocks, axis=1) if blocks
             else np.zeros((n_eval, 0)))
        return cont.c0_eval, B, col_piece

    def _coef_values(self, x):
        cont = self.s.continuum
        return np.array([self._param(src, x)
                         for piece in cont.pieces for src in piece.coef_src])

    # --------------------------------------------------------------------- LSF
    def _lsf_apply(self, flux_full, chunk_ids=None):
        """Mirror InstrumentLSF.__call__: OVERRUN-PADDED fixed-size slices, pad-mode
        fill of the over-read tail, per-chunk 'same' convolution, tail restore
        from the ORIGINAL input, sequential writes in chunk order.

        The padding is not cosmetic. The JAX operator PADS the working array by the
        overrun (``tahr/lsf.py``, the ``overrun`` block in ``InstrumentLSF.__call__``,
        sliced back off at the return) and this must match it exactly. The tempting
        alternative, clamping the slice start to ``n - max_chunk_len``, disagrees with
        it whenever

            max(chunk_starts) + max_chunk_len > n_wave

        and agrees bit-for-bit otherwise. A clamped start does three wrong things at once:
        it convolves the WRONG pixels (those between the clamped and true start) with this
        chunk's kernel, leaves the chunk's real pixels unconvolved, and restores ``orig``
        over a later region -- undoing an earlier chunk's convolution.

        The overrun case is easy to meet and not exotic: ``max_chunk_len`` is a GLOBAL
        maximum over chunks, so one short trailing chunk (a spliced optical arm, or just a
        window near the red end of a UV grid) inherits a slice length set by the widest
        chunk somewhere else entirely. On a joint UV+optical model a clamped start cost
        ~120 nats, all of it on the ~100 pixels of the trailing optical chunk, and it can
        shift a sampled posterior by tens of nats while a single-point build check still
        passes.
        """
        s = self.s
        n = flux_full.shape[0]
        L = s.max_chunk_len
        edge = s.pad_mode == "edge"
        # Pad by the overrun so no slice ever runs past the end, exactly as the JAX
        # operator does. Computed over ALL chunks (not just ``chunk_ids``) so a subset
        # call sees the same geometry as a full one.
        overrun = (max(0, int(np.max(s.chunk_starts)) + L - n)
                   if len(s.chunk_starts) else 0)
        if overrun:
            tail_fill = flux_full[-1] if edge else 1.0
            work = np.concatenate(
                [flux_full, np.full(overrun, tail_fill, dtype=flux_full.dtype)])
        else:
            work = flux_full
        out = work.copy()
        orig = work
        ids = range(len(s.chunk_starts)) if chunk_ids is None else chunk_ids
        idx_L = np.arange(L)
        for c in ids:
            start = int(s.chunk_starts[c])           # no clamp: `work` is long enough
            chunk = out[start:start + L].copy()
            chunk_len = int(s.chunk_stops[c]) - start
            mask = idx_L < chunk_len
            fill = chunk[chunk_len - 1] if edge else 1.0
            chunk = np.where(mask, chunk, fill)
            conv = np.convolve(chunk, self._kernels[c], mode="same")
            corrected = np.where(mask, conv, orig[start:start + L])
            out[start:start + L] = corrected
        return out[:n] if overrun else out

    # ------------------------------------------- marginal columns (chunked LSF)
    def _build_column_plan(self):
        """Static plan for the marginal design matrix, or None if it does not apply.

        Column k is ``M_k = LSF(S0(e ⊙ B_k)) − LSF(0)`` (``tahr.linear_marginal.
        model_affine_parts``), i.e. the LINEAR part of the chunked LSF applied to an
        input that is zero outside the column's piece. For chunks that are sorted and
        disjoint (what ``tahr.lsf._merge_overlapping_chunks`` builds) the sequential
        scan of :meth:`_lsf_apply` reduces exactly to, per output pixel ``p``:

        * ``p`` inside chunk ``c``'s ``[start, stop)``, ``i = p − start``::

              Σ_{j < chunk_len} z[start + j] · k_c[i + h − j]
              + fill · Σ_{chunk_len ≤ j < max_chunk_len} k_c[i + h − j]

          with ``h = (klen − 1) // 2`` ('same' alignment) and ``fill = z[stop − 1]``
          in "edge" mode, 0 in "constant" mode (the constant 1.0 fill is LSF(0) and
          cancels). The over-read tail is bounded by the GLOBAL ``max_chunk_len``,
          exactly as the slice is -- the overrun padding only keeps that slice in
          range and never reaches an in-chunk output, so neither does it here.
        * ``p`` in no chunk: 0. The LSF passes such a pixel through, but JAX
          scatters the column input only at chunk pixels (``model_affine_parts`` with
          ``chunk_idx = lsf.chunk_indices_flat``), so it is 0 there; twin eval pixels
          outside every chunk (only the legacy ``eval_set="hull"`` rule's whole-window
          keep for an overrunning chunk creates them) must not leak into M, and here
          they cannot.

        Earlier chunks never write a later chunk's in-chunk pixels (their tail
        restore writes ``orig``, i.e. unchanged values), which is what makes the
        per-chunk form exact; it needs sorted, disjoint, in-grid chunks, and returns
        None (full-grid fallback) otherwise. Each column therefore only needs its
        piece's eval rows convolved, read at the likelihood rows within the kernel
        half-width -- not the whole ``max_chunk_len`` slice of every chunk the piece
        touches, on two full-grid temporaries, per column, per call.
        """
        s = self.s
        cont = s.continuum
        if (s.mode != "chunked" or cont is None or not cont.marginal
                or self._kernels is None or len(s.chunk_starts) == 0):
            return None
        starts = np.asarray(s.chunk_starts, np.int64)
        stops = np.asarray(s.chunk_stops, np.int64)
        n, L = int(s.n_wave), int(s.max_chunk_len)
        if (np.any(starts < 0) or np.any(stops > n) or np.any(stops <= starts)
                or np.any(stops - starts > L) or np.any(starts[1:] < stops[:-1])):
            return None
        K = int(self._kernels.shape[1])
        h = (K - 1) // 2
        edge = s.pad_mode == "edge"
        sel = np.asarray(s.sel_full, np.int64)
        if np.any(np.diff(sel) <= 0):
            return None
        eval_idx = np.asarray(s.eval_idx, np.int64)

        raw, col0 = [], 0
        for piece in cont.pieces:
            n_cols = len(piece.loc_src) + (2 if piece.anchor_edges else 0)
            S = eval_idx[piece.eval_sel]           # full-grid pixel of each piece row
            blocks = []
            for c in range(starts.shape[0]):
                st, sp = int(starts[c]), int(stops[c])
                J = np.flatnonzero((S >= st) & (S < sp))
                if J.size == 0:
                    continue
                a, b = int(S[J[0]]), int(S[J[-1]]) + 1
                lo, hi = max(st, a - h), min(sp, b + h)
                r_lo, r_hi = (int(v) for v in np.searchsorted(sel, [lo, hi]))
                if r_hi <= r_lo:
                    continue                       # no likelihood pixel in reach
                rows = np.arange(r_lo, r_hi, dtype=np.int64)
                p = sel[rows]
                fill_pos = tail = None
                if edge and int(S[J[-1]]) == sp - 1:
                    # kernel taps t = i + h - j over the fill slots j in [chunk_len, L)
                    chunk_len = sp - st
                    k = self._kernels[c]
                    tail = np.zeros(rows.shape[0])
                    for r, ii in enumerate(p - st):
                        t_lo = max(0, int(ii) + h - L + 1)
                        t_hi = min(K - 1, int(ii) + h - chunk_len)
                        if t_hi >= t_lo:
                            tail[r] = float(np.sum(k[t_lo:t_hi + 1]))
                    fill_pos = int(J[-1])
                blocks.append(_ConvBlock(
                    pos=J, seg_off=S[J] - a, n_in=b - a, kernel=self._kernels[c],
                    rows=rows, m_idx=p - a + h, fill_pos=fill_pos, tail=tail))
            raw.append((col0, n_cols, blocks))
            col0 += n_cols
        if cont.mu is None or col0 != len(cont.mu):
            return None

        all_rows = [blk.rows for _, _, bl in raw for blk in bl]
        rows = (np.unique(np.concatenate(all_rows)) if all_rows
                else np.zeros(0, np.int64))
        for _, _, blocks in raw:
            for blk in blocks:
                blk.rows = np.searchsorted(rows, blk.rows)
        return _ColumnPlan(rows=rows, n_c=col0,
                           pieces=tuple((c0_, nc, tuple(bl)) for c0_, nc, bl in raw))

    def _marginal_columns_restricted(self, e, x):
        """Design matrix on the plan's compact rows, ``(len(plan.rows), n_c)``."""
        plan = self._col_plan
        M = np.zeros((plan.rows.shape[0], plan.n_c))
        need = [bool(blocks) for _, _, blocks in plan.pieces]
        for pi, (piece, Bp) in enumerate(zip(self.s.continuum.pieces,
                                             self._bases(x, need))):
            if need[pi]:
                self._plan_piece_columns(pi, e[piece.eval_sel, None] * Bp, M)
        return M

    def _plan_piece_columns(self, pi, X, M):
        """Write piece ``pi``'s columns into the compact ``M`` from its piece-row
        values ``X`` (n_piece_eval, n_cols) -- ``e * B`` in a likelihood call."""
        col0, n_cols, blocks = self._col_plan.pieces[pi]
        cols = slice(col0, col0 + n_cols)
        for blk in blocks:
            if blk.contiguous:
                seg = X[blk.pos]
            else:
                seg = np.zeros((blk.n_in, n_cols))
                seg[blk.seg_off] = X[blk.pos]
            for j in range(n_cols):
                M[blk.rows, col0 + j] = np.convolve(seg[:, j], blk.kernel)[blk.m_idx]
            if blk.fill_pos is not None:
                M[blk.rows, cols] += blk.tail[:, None] * X[blk.fill_pos][None, :]

    def check_column_plan(self, *, seed=0):
        """Max |plan − full-grid operator| over the design matrix at the likelihood
        pixels, on random piece-row values; 0.0 when there is no plan.

        The reference is independent of the plan: column by column, ``LSF(z_k) − LSF(0)``
        through :meth:`_lsf_apply` over ALL chunks (the operator tested pixel-for-pixel
        against ``InstrumentLSF``), with ``z_k`` zero outside every chunk -- JAX's
        ``model_affine_parts`` semantics. Not the subset-chunk trick of
        :meth:`_marginal_columns_full`, which is wrong in a geometry the plan gets right.
        Costs one full-grid LSF per column, once (run at freeze time, not per call)."""
        plan = self._col_plan
        if plan is None:
            return 0.0
        s = self.s
        rng = np.random.default_rng(seed)
        in_chunk = np.zeros(s.n_wave, bool)
        for st, sp in zip(s.chunk_starts, s.chunk_stops):
            in_chunk[int(st):int(sp)] = True
        base = self._lsf_apply(np.zeros(s.n_wave))
        M = np.zeros((plan.rows.shape[0], plan.n_c))
        ref = np.zeros((s.sel_full.shape[0], plan.n_c))
        for pi, piece in enumerate(s.continuum.pieces):
            col0, n_cols, blocks = plan.pieces[pi]
            X = rng.uniform(0.2, 1.2, (piece.eval_sel.shape[0], n_cols))
            if blocks:
                self._plan_piece_columns(pi, X, M)
            pix = np.asarray(s.eval_idx)[piece.eval_sel]
            for j in range(n_cols):
                z = np.zeros(s.n_wave)
                z[pix] = X[:, j]
                z[~in_chunk] = 0.0
                ref[:, col0 + j] = (self._lsf_apply(z) - base)[s.sel_full]
        got = np.zeros_like(ref)
        got[plan.rows] = M
        return float(np.max(np.abs(got - ref))) if ref.size else 0.0

    # ------------------------------------------------ LSF at the likelihood rows
    def _chunk_layout_ok(self):
        """Sorted, disjoint, non-empty, in-grid chunks and strictly increasing
        likelihood / eval pixels: the layout the exact per-chunk reductions assume."""
        s = self.s
        if s.mode != "chunked" or self._kernels is None or len(s.chunk_starts) == 0:
            return False
        starts = np.asarray(s.chunk_starts, np.int64)
        stops = np.asarray(s.chunk_stops, np.int64)
        n, L = int(s.n_wave), int(s.max_chunk_len)
        return not (np.any(starts < 0) or np.any(stops > n) or np.any(stops <= starts)
                    or np.any(stops - starts > L) or np.any(starts[1:] < stops[:-1])
                    or np.any(np.diff(np.asarray(s.sel_full)) <= 0)
                    or np.any(np.diff(np.asarray(s.eval_idx)) <= 0))

    def _build_sel_lsf(self):
        """:class:`_SelLSF` for this spec's likelihood path, or None (full operator).

        Q and the static input: the marginal path convolves ``e * c0``, which is an
        exact 0.0 wherever ``c0`` is (every continuum-piece pixel), so Q is the eval
        pixels with ``c0 != 0``, ``f_s`` is 0 at the others and 1.0 off the eval set;
        the fixed-continuum and sampled-coefficient paths have Q = every eval pixel,
        ``f_s`` = 1. ``self._sel_q`` / ``self._sel_c0`` select and scale ``e`` on the
        marginal path (None: all eval pixels, unscaled)."""
        s = self.s
        if not self._chunk_layout_ok():
            return None
        ev = np.asarray(s.eval_idx, np.int64)
        f_s = np.ones(s.n_wave)
        cont = s.continuum
        self._sel_q = self._sel_c0 = None
        if cont is not None and cont.marginal:
            c0 = np.asarray(cont.c0_eval, np.float64)
            q = np.flatnonzero(c0 != 0.0)
            f_s[ev[c0 == 0.0]] = 0.0
            self._sel_q, self._sel_c0 = q, c0[q]
            return _SelLSF(self, ev[q], f_s)
        return _SelLSF(self, ev, f_s)

    def _m_sel(self, values):
        """The LSF of the model at the likelihood rows, given the model at the eval
        pixels (``e * c0`` on the marginal path, ``e`` or ``e * cont`` otherwise)."""
        s = self.s
        if self._sel_lsf is None:
            full = np.ones(s.n_wave)
            full[s.eval_idx] = values
            return self._lsf_apply(full)[s.sel_full]
        if self._sel_q is not None:
            values = values[self._sel_q]
        return self._sel_lsf(values - 1.0)

    def check_sel_lsf(self, *, seed=0):
        """Max |:class:`_SelLSF` - full operator| at the likelihood rows over random O(1)
        eval-pixel values (the marginal path's static zeros kept); 0.0 when unused.
        The reference is :meth:`_lsf_apply` on the full grid, exactly the input the
        likelihood would build. Run once per spec at freeze time."""
        if self._sel_lsf is None:
            return 0.0
        s = self.s
        rng = np.random.default_rng(seed)
        dev = 0.0
        for _ in range(3):
            vals = rng.uniform(0.0, 1.2, s.eval_idx.shape[0])
            if self._sel_q is not None:
                c0 = np.asarray(s.continuum.c0_eval, np.float64)
                vals = vals * c0
            full = np.ones(s.n_wave)
            full[s.eval_idx] = vals
            ref = self._lsf_apply(full)[s.sel_full]
            got = self._m_sel(vals)
            dev = max(dev, float(np.max(np.abs(got - ref))) if ref.size else 0.0)
        return dev

    def _marginal_columns_full(self, e, x):
        """Full-grid reference for the design matrix, ``(len(sel_full), n_c)``.

        The original implementation, kept verbatim as the test reference and the
        fallback for chunk layouts :meth:`_build_column_plan` declines. Every column
        allocates two full-grid arrays and convolves the whole ``max_chunk_len`` slice
        of each chunk its piece touches."""
        s = self.s
        cont = s.continuum
        _, B, col_piece = self._continuum_parts(x)
        base = cont.lsf_base_full
        n_c = B.shape[1]
        M_sel = np.empty((s.sel_full.shape[0], n_c))
        for k in range(n_c):
            chunk_ids = cont.pieces[col_piece[k]].chunk_ids
            zfull = np.zeros(s.n_wave)
            zfull[s.eval_idx] = e * B[:, k]
            colfull = base.copy()
            # LSF(z) equals LSF(0)=base outside this column's piece chunks
            # (its domain bounds the input support), so convolve only those.
            conv = self._lsf_apply(zfull, chunk_ids=chunk_ids)
            for cc in chunk_ids:
                # Same overrun rule as _lsf_apply: take the chunk's TRUE span, clipped to
                # the grid, never a clamped start. With marginalize_continuum=True the
                # whole line profile lives in these columns (c0_eval is zero at every
                # masked pixel), so a clamped start here would carry the whole of the
                # error described in _lsf_apply.
                start = int(s.chunk_starts[cc])
                stop = min(start + s.max_chunk_len, s.n_wave)
                colfull[start:stop] = conv[start:stop]
            M_sel[:, k] = (colfull - base)[s.sel_full]
        return M_sel

    # -------------------------------------------------------------- likelihood
    def _one(self, y):
        x, logjac = self._y_to_x_and_logjac(y)
        dp = self._derived_prior(x)
        if dp == -np.inf:
            # Skip the Voigt entirely: the point is dead whatever the model says.
            # A real speedup for the pool (dead corners are a third of the box at
            # typical prior widths), and it is what the JAX side's
            # jnp.where(isfinite(dp), ...) is written to match exactly.
            return -np.inf
        return self.loglike_from_x(x) + logjac + self._prior_correction(x) + dp

    def loglike_x(self, x):
        """Batched log-LIKELIHOOD on the sampling axis (no Jacobian, no prior
        correction) — what nested samplers consume with a box prior + ordering
        via order statistics. ``(n,) -> float`` or ``(B, n) -> (B,)``."""
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            return self.loglike_from_x(x)
        return np.array([self.loglike_from_x(row) for row in x], np.float64)

    def loglike_from_x(self, x):
        """Log-likelihood of ONE point ``x`` (shape ``(n,)``) on the sampling axis.

        Gaussian over the likelihood pixels (``spec.flux_sel``, ``spec.inv_var_sel``).
        With a marginalized continuum (``spec.continuum.marginal``) the knot
        coefficients are integrated out exactly (:meth:`_marginal_ll`); with sampled
        coefficients, or no continuum, it is the plain Gaussian likelihood of the full
        model. No transform Jacobian and no prior terms are included."""
        s = self.s
        e = self._absorption(x)                       # at eval pixels
        cont = s.continuum

        if cont is None:
            if s.mode == "identity":
                return self._gauss_ll(e)
            return self._gauss_ll(self._m_sel(e))

        if not cont.marginal:
            # sampled coefficients: plain Gaussian likelihood at the full model
            c0, B, _ = self._continuum_parts(x)
            cvals = self._coef_values(x)
            cont_eval = c0 + B @ cvals
            if s.mode == "identity":
                return self._gauss_ll(e * cont_eval)
            return self._gauss_ll(self._m_sel(e * cont_eval))

        if s.mode == "identity":
            c0, B, _ = self._continuum_parts(x)
            return self._marginal_ll(e * c0, e[:, None] * B)

        m0_sel = self._m_sel(e * cont.c0_eval)
        if self._col_plan is None:
            return self._marginal_ll(m0_sel, self._marginal_columns_full(e, x))
        return self._marginal_ll(m0_sel, self._marginal_columns_restricted(e, x),
                                 rows=self._col_plan.rows)

    def _gauss_ll(self, model_sel):
        s = self.s
        r = (model_sel - s.flux_sel)
        return float(np.sum(-0.5 * r * r * s.inv_var_sel
                            + 0.5 * np.log(s.inv_var_sel) - _HALF_LN_2PI))

    def _marginal_ll(self, m0_sel, M_sel, rows=None):
        """Mirror tahr.linear_marginal.marginal_loglike.

        ``rows`` (positions in the likelihood pixels) means ``M_sel`` holds only those
        rows -- every other row of the design matrix is exactly zero and drops out of
        MᵀWM and MᵀW r0. The residual quadratic and normalization still run over
        every likelihood pixel."""
        s = self.s
        cont = s.continuum
        r0 = s.flux_sel - m0_sel
        W = s.inv_var_sel
        if rows is None:
            MW = M_sel * W[:, None]
            b_data = MW.T @ r0
        else:
            MW = M_sel * W[rows, None]
            b_data = MW.T @ r0[rows]
        A = M_sel.T @ MW + np.diag(1.0 / (cont.sigma_c * cont.sigma_c))
        b = b_data + cont.mu / (cont.sigma_c * cont.sigma_c)
        L = np.linalg.cholesky(A)
        z = solve_triangular(L, b, lower=True)
        quad0 = float(np.sum(r0 * W * r0))
        return float(
            -0.5 * quad0
            - 0.5 * np.sum((cont.mu / cont.sigma_c) ** 2)
            + 0.5 * np.sum(z * z)
            - np.sum(np.log(np.diag(L)))
            - np.sum(np.log(cont.sigma_c))
            - r0.shape[0] * _HALF_LN_2PI
            + 0.5 * np.sum(np.log(W))
        )


class JointNumpyLogPosterior:
    """Sum of per-dataset :class:`NumpyLogPosterior` likelihoods over ONE parameter
    vector, plus the (shared) transform Jacobian and prior terms — the twin of a
    :class:`tahr.JointPipeline` log-posterior. Same call conventions."""

    def __init__(self, spec: JointFrozenSpec, **flags):
        """``flags``: the :class:`NumpyLogPosterior` path switches (``restrict_columns``,
        ``fused_tau``, ...), applied to every dataset's twin."""
        self.s = spec
        self.twins = [NumpyLogPosterior(sk, **flags) for sk in spec.specs]

    def __call__(self, y):
        y = np.asarray(y, np.float64)
        if y.ndim == 1:
            return self._one(y)
        return np.array([self._one(row) for row in y], np.float64)

    def _one(self, y):
        t0 = self.twins[0]
        x, logjac = t0._y_to_x_and_logjac(y)
        dp = t0._derived_prior(x)
        if dp == -np.inf:
            return -np.inf
        return self.loglike_from_x(x) + logjac + t0._prior_correction(x) + dp

    def loglike_x(self, x):
        """Batched joint log-likelihood on the sampling axis: ``(n,) -> float`` or
        ``(B, n) -> (B,)``. Same contract as :meth:`NumpyLogPosterior.loglike_x`."""
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            return self.loglike_from_x(x)
        return np.array([self.loglike_from_x(row) for row in x], np.float64)

    def loglike_from_x(self, x):
        """Sum over datasets of :meth:`NumpyLogPosterior.loglike_from_x` at one point ``x``."""
        return float(sum(t.loglike_from_x(x) for t in self.twins))


def make_log_posterior(spec):
    """The NumPy log-posterior for a single or joint frozen spec."""
    if isinstance(spec, JointFrozenSpec):
        return JointNumpyLogPosterior(spec)
    return NumpyLogPosterior(spec)
