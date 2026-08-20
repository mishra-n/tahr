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


class NumpyLogPosterior:
    """Callable ``(n,) -> float`` and ``(B, n) -> (B,)`` log-posterior."""

    def __init__(self, spec: FrozenModelSpec):
        self.s = spec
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

        if s.mode == "identity":
            if cont is None:
                model_sel = e
                ll = self._gauss_ll(model_sel)
            else:
                m0 = e * cont.c0_eval
                M = e[:, None] * cont.B_eval
                ll = self._marginal_ll(m0, M)
        else:
            if cont is None:
                full = np.ones(s.n_wave)
                full[s.eval_idx] = e
                m0_full = self._lsf_apply(full)
                ll = self._gauss_ll(m0_full[s.sel_full])
            else:
                full = np.ones(s.n_wave)
                full[s.eval_idx] = e * cont.c0_eval
                m0_full = self._lsf_apply(full)
                base = cont.lsf_base_full
                n_c = cont.B_eval.shape[1]
                M_sel = np.empty((s.sel_full.shape[0], n_c))
                for k in range(n_c):
                    zfull = np.zeros(s.n_wave)
                    zfull[s.eval_idx] = e * cont.B_eval[:, k]
                    colfull = base.copy()
                    # LSF(z) equals LSF(0)=base outside this column's chunks
                    # (input is zero there), so convolve only its own chunks.
                    conv = self._lsf_apply(zfull, chunk_ids=cont.col_chunks[k])
                    for cc in cont.col_chunks[k]:
                        s0 = int(s.chunk_starts[cc])
                        start = min(max(s0, 0), s.n_wave - s.max_chunk_len)
                        stop = start + s.max_chunk_len
                        colfull[start:stop] = conv[start:stop]
                    M_sel[:, k] = (colfull - base)[s.sel_full]
                ll = self._marginal_ll(m0_full[s.sel_full], M_sel)

        return ll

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
