"""NumPy twin of the tahr log-posterior — fork-safe, single-threaded, exact*.

Replicates ``SamplingProblem.log_posterior_from_y`` operation-for-operation from
a :class:`~tahr.fastlike.spec.FrozenModelSpec`: the sigmoid box + ordered
transforms (with the same 1e-300 log floors), the Voigt forward model
(``scipy.special.wofz`` instead of exojax's rewofz series — see
``fastlike.voigt`` for the accuracy note: the ~1e-5 flux difference is the JAX
side's approximation), the chunked LSF convolution (same clamped slices, pad
fills and tail restores as ``tahr/lsf.py``), the exact marginal continuum
likelihood, and the prior corrections.

(*) exact up to (a) wofz-vs-rewofz — measured |Δ log-posterior| ~0.1 on the
22-param GTO fit, far below posterior width; (b) sigmoid-inverse clipping within
~1e-9 of a hard bound. Both are asserted and attributed in
``tahr/tests/test_fastlike.py``.

This module MUST NOT import jax or tahr (enforced by a subprocess test) — that
is the whole point: plain fork ``multiprocessing`` workers with one thread each.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit

from ._constants import C_AS, C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI, THERMAL_B_COEF
from .spec import FrozenModelSpec
from .voigt import voigt_H

__all__ = ["NumpyLogPosterior"]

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


class NumpyLogPosterior:
    """Callable ``(n,) -> float`` and ``(B, n) -> (B,)`` log-posterior."""

    def __init__(self, spec: FrozenModelSpec):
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

    def _absorption(self, x):
        s = self.s
        tau = np.zeros(s.wave_eval.shape[0])
        for ab in s.absorbers:
            v = self._param(ab.v_src, x)
            N_ion = np.array([self._param(sc, x) for sc in ab.N_src])
            b_line = self._b_per_line(ab, x)
            opz = (1.0 + ab.z) * (1.0 + v / C_KMS)
            nu_rest = C_AS / (s.wave_eval / opz)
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
        # 1e-3·domain gap) are used verbatim there, so projecting them here made
        # the twin evaluate a different spline than the model it mirrors —
        # measured as a 2.07 log-posterior mismatch on the production GTO fit,
        # while an unfitted pipeline with evenly spaced knots agreed to 1e-13.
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

    def _continuum_parts(self, x):
        """(c0_eval, B (n_eval, n_c), per-column piece index) at the current x."""
        cont = self.s.continuum
        n_eval = self.s.wave_eval.shape[0]
        blocks, col_piece = [], []
        for pi, piece in enumerate(cont.pieces):
            Bp = self._piece_basis(pi, piece, x)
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
        """Mirror InstrumentLSF.__call__: clamped fixed-size slices, pad-mode
        fill of the over-read tail, per-chunk 'same' convolution, tail restore
        from the ORIGINAL input, sequential writes in chunk order."""
        s = self.s
        n = flux_full.shape[0]
        L = s.max_chunk_len
        out = flux_full.copy()
        orig = flux_full
        ids = range(len(s.chunk_starts)) if chunk_ids is None else chunk_ids
        edge = s.pad_mode == "edge"
        idx_L = np.arange(L)
        for c in ids:
            s0 = int(s.chunk_starts[c])
            start = min(max(s0, 0), n - L)           # lax.dynamic_slice clamp
            chunk = out[start:start + L].copy()
            chunk_len = int(s.chunk_stops[c]) - s0
            mask = idx_L < chunk_len
            fill = chunk[chunk_len - 1] if edge else 1.0
            chunk = np.where(mask, chunk, fill)
            conv = np.convolve(chunk, self._kernels[c], mode="same")
            corrected = np.where(mask, conv, orig[start:start + L])
            out[start:start + L] = corrected
        return out

    # -------------------------------------------------------------- likelihood
    def _one(self, y):
        x, logjac = self._y_to_x_and_logjac(y)
        return self.loglike_from_x(x) + logjac + self._prior_correction(x)

    def loglike_x(self, x):
        """Batched log-LIKELIHOOD on the sampling axis (no Jacobian, no prior
        correction) — what nested samplers consume with a box prior + ordering
        via order statistics. ``(n,) -> float`` or ``(B, n) -> (B,)``."""
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            return self.loglike_from_x(x)
        return np.array([self.loglike_from_x(row) for row in x], np.float64)

    def loglike_from_x(self, x):
        s = self.s
        e = self._absorption(x)                       # at eval pixels
        cont = s.continuum

        if cont is None:
            if s.mode == "identity":
                return self._gauss_ll(e)
            full = np.ones(s.n_wave)
            full[s.eval_idx] = e
            return self._gauss_ll(self._lsf_apply(full)[s.sel_full])

        c0, B, col_piece = self._continuum_parts(x)

        if not cont.marginal:
            # sampled coefficients: plain Gaussian likelihood at the full model
            cvals = self._coef_values(x)
            cont_eval = c0 + B @ cvals
            if s.mode == "identity":
                return self._gauss_ll(e * cont_eval)
            full = np.ones(s.n_wave)
            full[s.eval_idx] = e * cont_eval
            return self._gauss_ll(self._lsf_apply(full)[s.sel_full])

        if s.mode == "identity":
            return self._marginal_ll(e * c0, e[:, None] * B)

        full = np.ones(s.n_wave)
        full[s.eval_idx] = e * c0
        m0_full = self._lsf_apply(full)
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
                s0 = int(s.chunk_starts[cc])
                start = min(max(s0, 0), s.n_wave - s.max_chunk_len)
                stop = start + s.max_chunk_len
                colfull[start:stop] = conv[start:stop]
            M_sel[:, k] = (colfull - base)[s.sel_full]
        return self._marginal_ll(m0_full[s.sel_full], M_sel)

    def _gauss_ll(self, model_sel):
        s = self.s
        r = (model_sel - s.flux_sel)
        return float(np.sum(-0.5 * r * r * s.inv_var_sel
                            + 0.5 * np.log(s.inv_var_sel) - _HALF_LN_2PI))

    def _marginal_ll(self, m0_sel, M_sel):
        """Mirror tahr.linear_marginal.marginal_loglike."""
        s = self.s
        cont = s.continuum
        r0 = s.flux_sel - m0_sel
        W = s.inv_var_sel
        MW = M_sel * W[:, None]
        A = M_sel.T @ MW + np.diag(1.0 / (cont.sigma_c * cont.sigma_c))
        b = MW.T @ r0 + cont.mu / (cont.sigma_c * cont.sigma_c)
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
