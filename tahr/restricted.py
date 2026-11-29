"""Exact evaluation of the forward model at the likelihood pixels only.

The LM residual and the JAX log-likelihood only ever READ the model at the
likelihood pixels ``sel`` (inside a fit window, finite sigma > 0). The full-grid
paths (``AbsorptionPipeline._call_chunked``, :func:`tahr.linear_marginal.
model_affine_parts`) nevertheless evaluate tau at every LSF-chunk pixel and convolve
every chunk's whole ``max_chunk_len`` slice -- and, for the marginalized continuum,
do that once per design-matrix column, on full-grid temporaries. A
:class:`RestrictedPlan` computes the same numbers from what the likelihood reads:

* tau / continuum only at ``E``, the chunk pixels within a kernel half-width of a
  likelihood pixel (the twin's ``eval_idx`` idea);
* the LSF as one ``'valid'`` convolution per run of nearby likelihood pixels;
* each marginal column from its own piece's ``E`` pixels, convolved and read at the
  likelihood rows within the kernel's reach -- the JAX analogue of the NumPy twin's
  ``tahr/fastlike/model.py::_build_column_plan``.

Exactness. For sorted, disjoint, in-grid chunks (what ``tahr.lsf.
_merge_overlapping_chunks`` builds) the sequential scan of ``InstrumentLSF.__call__``
reduces exactly, per output pixel ``p`` of chunk ``c`` (``i = p - start``,
``h = (K - 1) // 2``, ``L = max_chunk_len``), to

    y[p] = sum_{0 <= j < L} zc[j] * k_c[i + h - j]
    zc[j] = z[start + j] (j < chunk_len),  fill (chunk_len <= j < L),  0 (j < 0, j >= L)

with ``fill`` = 1.0 in "constant" mode and ``z[stop - 1]`` in "edge" mode: earlier
chunks never write a later chunk's in-chunk pixels (their tail restore writes the
ORIGINAL values back), and the overrun padding only keeps the slice in range. Pixels
in no chunk pass through unchanged, and the chunked paths scatter tau into a ONES
background, so such a likelihood pixel reads exactly 1.0 (0 in a design-matrix
column). Nothing here is approximate; the only differences from the full-grid
operator are floating-point summation order inside a convolution and the kernel
normalization being done once in NumPy (both ~1e-16 relative).

:func:`build_restricted_plan` returns ``None`` for any geometry this derivation does
not cover (unsorted / overlapping / out-of-grid chunks, an even kernel, an LSF type
other than ``InstrumentLSF`` / ``IdentityLSF``, no likelihood pixels); callers then
keep the full-grid path.
"""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from .bijectors import monotone_increasing
from .continuum import _cubic_spline_eval
from .lsf import IdentityLSF, InstrumentLSF
from .waveoffset import apply_wave_offsets

__all__ = ["RestrictedPlan", "build_restricted_plan"]

# Test/benchmark hook: False makes build_restricted_plan decline everything, so every
# caller keeps its full-grid path -- the reference the plan is tested against.
ENABLED = True


def build_restricted_plan(lsf, wave_aa, sel, continuum=None):
    """A :class:`RestrictedPlan`, or ``None`` when the geometry is not covered.

    ``sel`` are the likelihood pixels (strictly increasing indices into ``wave_aa``).
    Pass ``continuum`` (the template mosaic) to build the marginal design-matrix
    plan as well; its piece domains and knot counts are static, so the plan holds
    for every parameter value."""
    if not ENABLED:
        return None
    wave = np.asarray(wave_aa, np.float64)
    sel = np.asarray(sel, np.int64)
    if sel.ndim != 1 or sel.size == 0 or np.any(np.diff(sel) <= 0):
        return None
    if sel[0] < 0 or sel[-1] >= wave.shape[0]:
        return None
    if isinstance(lsf, IdentityLSF):
        return RestrictedPlan(None, wave, sel, continuum)
    if not isinstance(lsf, InstrumentLSF):
        return None
    n = int(lsf.n_wave)
    if n != wave.shape[0] or len(lsf.chunk_starts) == 0:
        return None
    starts = np.asarray(lsf.chunk_starts, np.int64)
    stops = np.asarray(lsf.chunk_stops, np.int64)
    L = int(lsf.max_chunk_len)
    K = len(lsf.kernels[0])
    if (K % 2 == 0 or lsf.pad_mode not in ("constant", "edge")
            or np.any(starts < 0) or np.any(stops > n) or np.any(stops <= starts)
            or np.any(stops - starts > L) or np.any(starts[1:] < stops[:-1])):
        return None
    return RestrictedPlan(lsf, wave, sel, continuum)


class RestrictedPlan:
    """Static geometry of the restricted evaluation (see the module docstring).

    Build with :func:`build_restricted_plan`. ``lsf=None`` is the identity-LSF plan
    (``E`` = the likelihood pixels, no convolution).

    Attributes: ``eval_idx`` / ``wave_eval`` (the pixels ``E`` where tau and the
    continuum are evaluated), ``sel``, ``n_sel``, ``n_wave``; with a continuum,
    ``n_c`` design-matrix columns and ``c0_eval`` (the mosaic's out-of-domain
    baseline at ``E``).
    """

    def __init__(self, lsf, wave, sel, continuum=None, *, merge_gap=None):
        self.n_wave = int(wave.shape[0])
        self.sel = sel
        self.n_sel = int(sel.shape[0])
        self.identity = lsf is None
        if self.identity:
            self.eval_idx = sel
            self.runs = ()
        else:
            self._build_runs(lsf, sel, merge_gap)
        self.wave_eval = wave[self.eval_idx]
        self.pieces = None
        if continuum is not None:
            self._build_columns(continuum)

    # ------------------------------------------------------------------ geometry
    def _build_runs(self, lsf, sel, merge_gap):
        starts = np.asarray(lsf.chunk_starts, np.int64)
        stops = np.asarray(lsf.chunk_stops, np.int64)
        L = int(lsf.max_chunk_len)
        ks = np.asarray(lsf.kernels, np.float64)
        K = ks.shape[1]
        h = (K - 1) // 2
        # InstrumentLSF.__call__ renormalizes each kernel by its sum when positive.
        sums = ks.sum(axis=1)
        self.kernels = [ks[c] / sums[c] if sums[c] > 0 else ks[c].copy()
                        for c in range(ks.shape[0])]
        self.starts, self.stops = starts, stops
        self.K, self.h, self.L = K, h, L
        self.edge = lsf.pad_mode == "edge"
        merge_gap = 2 * K if merge_gap is None else int(merge_gap)

        runs = []
        in_chunk_sel = np.zeros(sel.shape[0], bool)
        for c, (st, sp) in enumerate(zip(starts, stops)):
            m = np.flatnonzero((sel >= st) & (sel < sp))
            if m.size == 0:
                continue
            in_chunk_sel[m] = True
            loc = sel[m] - st
            brk = np.flatnonzero(np.diff(loc) > merge_gap) + 1
            for grp in np.split(np.arange(m.size), brk):
                o_lo, o_hi = int(loc[grp[0]]), int(loc[grp[-1]])
                cl = int(sp - st)
                j_lo, j_hi = o_lo - h, o_hi + h            # chunk-local, inclusive
                m_lo, m_hi = max(j_lo, 0), min(j_hi, cl - 1)
                n_left = m_lo - j_lo                       # zero pad before the slice
                n_mid = m_hi - m_lo + 1                    # in-chunk inputs (from E)
                n_tail = max(0, min(j_hi, L - 1) - max(m_hi + 1, cl) + 1)   # fill slots
                n_right = (j_hi - j_lo + 1) - n_left - n_mid - n_tail      # zero pad after
                runs.append(dict(c=c, sel_pos=m[grp], out_idx=loc[grp] - o_lo,
                                 g_lo=int(st) + m_lo, n_left=n_left, n_mid=n_mid,
                                 n_tail=n_tail, n_right=n_right))
        off = 0
        for r in runs:
            r["e_off"] = off
            off += r["n_mid"]
        self.eval_idx = (np.concatenate([np.arange(r["g_lo"], r["g_lo"] + r["n_mid"])
                                         for r in runs])
                         if runs else np.zeros(0, np.int64))
        if np.any(np.diff(self.eval_idx) <= 0):
            raise AssertionError("restricted plan: run input ranges overlap")
        self.runs = tuple(runs)
        # [run outputs ..., 1.0 for likelihood pixels in no chunk] -> sel order
        order = np.concatenate([r["sel_pos"] for r in runs]
                               + [np.flatnonzero(~in_chunk_sel)])
        self.perm = np.argsort(order)
        self.n_nochunk = int(np.sum(~in_chunk_sel))

    def _build_columns(self, continuum):
        """Per piece: its E positions and one block per chunk it reaches."""
        we = self.wave_eval
        c0 = np.ones(we.shape[0])
        pieces, col0 = [], 0
        for piece in continuum.pieces:
            lo, hi = piece._domain_aa()
            in_dom = (we >= lo) & (we <= hi)
            c0 = c0 - in_dom.astype(np.float64)
            pos = np.flatnonzero(in_dom)                       # indices into E
            n_cols = int(piece.knot_coef_raw.shape[0])
            blocks = [] if self.identity else self._piece_blocks(pos)
            pieces.append(dict(pos=pos, col0=col0, n_cols=n_cols, blocks=blocks,
                               cols=col0 + np.arange(n_cols)))
            col0 += n_cols
        self.pieces = pieces
        self.n_c = col0
        self.c0_eval = c0

    def _piece_blocks(self, pos):
        gpix = self.eval_idx[pos]
        h, K, L, sel = self.h, self.K, self.L, self.sel
        blocks = []
        for c, (st, sp) in enumerate(zip(self.starts, self.stops)):
            st, sp = int(st), int(sp)
            J = np.flatnonzero((gpix >= st) & (gpix < sp))
            if J.size == 0:
                continue
            a, b = int(gpix[J[0]]), int(gpix[J[-1]]) + 1
            r_lo, r_hi = (int(v) for v in np.searchsorted(sel, [max(st, a - h),
                                                                 min(sp, b + h)]))
            if r_hi <= r_lo:
                continue                                   # no likelihood pixel in reach
            rows = np.arange(r_lo, r_hi)
            seg_off = gpix[J] - a
            fill_pos = tail = None
            if self.edge and int(gpix[J[-1]]) == sp - 1:
                # "edge" fill = the column's value at the chunk's last pixel, which
                # this piece covers; tap sum over the fill slots j in [chunk_len, L).
                cl, k = sp - st, self.kernels[c]
                tail = np.zeros(rows.shape[0])
                for r, i in enumerate(sel[rows] - st):
                    t_lo = max(0, int(i) + h - L + 1)
                    t_hi = min(K - 1, int(i) + h - cl)
                    if t_hi >= t_lo:
                        tail[r] = float(np.sum(k[t_lo:t_hi + 1]))
                fill_pos = int(J[-1])
            blocks.append(dict(c=c, pos_in_piece=J, seg_off=seg_off, n_in=b - a,
                               contiguous=bool(np.array_equal(seg_off, np.arange(b - a))),
                               rows=rows, m_idx=sel[rows] - a + h,
                               fill_pos=fill_pos, tail=tail))
        return blocks

    # ----------------------------------------------------------------------- LSF
    def lsf_at_sel(self, z_eval):
        """``LSF(S(z))[sel]`` where ``S`` scatters ``z`` (values at ``E``) into a
        ONES background -- what ``_call_chunked`` builds."""
        if self.identity:
            return z_eval
        dt = z_eval.dtype
        outs = []
        for r in self.runs:
            mid = z_eval[r["e_off"]:r["e_off"] + r["n_mid"]]
            parts = []
            if r["n_left"]:
                parts.append(jnp.zeros(r["n_left"], dt))
            parts.append(mid)
            if r["n_tail"]:
                fill = mid[-1] if self.edge else jnp.asarray(1.0, dt)
                parts.append(jnp.broadcast_to(fill, (r["n_tail"],)))
            if r["n_right"]:
                parts.append(jnp.zeros(r["n_right"], dt))
            seg = jnp.concatenate(parts) if len(parts) > 1 else parts[0]
            out = jax.scipy.signal.convolve(seg, jnp.asarray(self.kernels[r["c"]]),
                                            mode="valid")
            outs.append(out[r["out_idx"]])
        if self.n_nochunk:
            outs.append(jnp.ones(self.n_nochunk, dt))
        return jnp.concatenate(outs)[self.perm]

    # --------------------------------------------------------------- model parts
    def wave_tau(self, model):
        """Wavelengths at ``E`` as seen by the optical depth (wavecal offsets)."""
        return apply_wave_offsets(jnp.asarray(self.wave_eval),
                                  getattr(model, "wave_offsets", ()))

    def tau(self, model):
        """Total optical depth of ``model``'s absorbers at the evaluation pixels."""
        wave_tau = self.wave_tau(model)
        tau = jnp.zeros_like(wave_tau)
        for a in model.absorbers:
            tau = tau + a.tau(wave_tau)
        return tau

    def model_at_sel(self, model):
        """``== model._call_chunked(wave)[sel]`` (``model(wave)[sel]`` for the
        identity LSF), continuum included when the model has one."""
        return self.model_at_sel_from_tau(model, self.tau(model))

    def model_at_sel_from_tau(self, model, tau):
        """:meth:`model_at_sel` from a precomputed optical depth ``tau``."""
        e = jnp.exp(-tau)
        if model.continuum is not None:
            e = e * model.continuum(jnp.asarray(self.wave_eval))
        return self.lsf_at_sel(e)

    def affine_parts_at_sel(self, model):
        """``(m0_full[sel], M_rows[:, sel].T)`` of :func:`tahr.linear_marginal.
        model_affine_parts`, computed at the likelihood pixels only."""
        return self.affine_parts_from_tau(model, self.tau(model))

    def affine_parts_from_tau(self, model, tau):
        """:meth:`affine_parts_at_sel` from a precomputed optical depth ``tau``."""
        if self.pieces is None:
            raise ValueError("this plan was built without a continuum")
        e = jnp.exp(-tau)
        m0_S = self.lsf_at_sel(e * jnp.asarray(self.c0_eval))
        M = jnp.zeros((self.n_sel, self.n_c), e.dtype)
        wave_e = jnp.asarray(self.wave_eval)
        for piece, pp in zip(model.continuum.pieces, self.pieces):
            if not pp["pos"].size or not (self.identity or pp["blocks"]):
                continue
            lo, hi = piece._domain_aa()
            locs = monotone_increasing(piece.knot_loc_raw, lo, hi,
                                       anchor_edges=piece.anchor_edges)
            safe = jnp.clip(wave_e[pp["pos"]], locs[0], locs[-1])
            unit = jnp.eye(pp["n_cols"], dtype=e.dtype)
            Bp = jax.vmap(lambda e_k: _cubic_spline_eval(safe, locs, e_k,
                                                         bc_type=piece.bc_type))(unit)
            X = e[pp["pos"]][None, :] * Bp                     # (n_cols, n_piece_E)
            if self.identity:
                M = M.at[pp["pos"][:, None], pp["cols"][None, :]].set(X.T)
                continue
            for blk in pp["blocks"]:
                Xb = X[:, blk["pos_in_piece"]]
                if not blk["contiguous"]:
                    # The chunk pixels between this piece's E pixels are not in E,
                    # i.e. farther than h from every likelihood pixel, so the zero
                    # placed there never reaches a row read below.
                    Xb = jnp.zeros((pp["n_cols"], blk["n_in"]), e.dtype).at[
                        :, blk["seg_off"]].set(Xb)
                k = jnp.asarray(self.kernels[blk["c"]])
                conv = jax.vmap(lambda col: jax.scipy.signal.convolve(col, k,
                                                                      mode="full"))(Xb)
                vals = conv[:, blk["m_idx"]].T                 # (n_rows, n_cols)
                if blk["fill_pos"] is not None:
                    vals = vals + (jnp.asarray(blk["tail"])[:, None]
                                   * X[:, blk["fill_pos"]][None, :])
                M = M.at[blk["rows"][:, None], pp["cols"][None, :]].set(vals)
        return m0_S, M

    def fingerprint(self) -> str:
        """Content hash of everything this plan bakes into a traced program as a
        constant (index arrays, kernels, run / piece / block layout, the eval
        wavelengths). Two plans with equal fingerprints trace identically;
        :mod:`tahr.fit` keys its compiled LM on it."""
        fp = self.__dict__.get("_fingerprint")
        if fp is None:
            h = hashlib.sha1()

            def feed(x):
                if isinstance(x, np.ndarray):
                    a = np.ascontiguousarray(x)
                    h.update(f"a{a.dtype.str}{a.shape}".encode())
                    h.update(a.tobytes())
                elif isinstance(x, dict):
                    for k in sorted(x):
                        h.update(f"k{k}".encode())
                        feed(x[k])
                elif isinstance(x, (list, tuple)):
                    h.update(f"l{len(x)}".encode())
                    for v in x:
                        feed(v)
                elif x is None or isinstance(x, (bool, int, float, str, np.generic)):
                    h.update(f"s{type(x).__name__}{x!r}".encode())
                else:
                    raise TypeError(f"RestrictedPlan.fingerprint: {type(x).__name__}")

            feed({k: v for k, v in self.__dict__.items() if not k.startswith("_")})
            fp = self._fingerprint = h.hexdigest()
        return fp

    def describe(self) -> dict:
        """Plan sizes (grid, likelihood and evaluation pixels, runs, columns) for logging."""
        d = dict(n_wave=self.n_wave, n_sel=self.n_sel, n_eval=int(self.eval_idx.size),
                 identity=self.identity)
        if not self.identity:
            d.update(n_runs=len(self.runs), n_nochunk=self.n_nochunk,
                     run_seg_lens=[r["n_left"] + r["n_mid"] + r["n_tail"] + r["n_right"]
                                   for r in self.runs])
        if self.pieces is not None:
            d["n_c"] = self.n_c
            d["blocks"] = [[(b["n_in"], int(b["rows"].size)) for b in p["blocks"]]
                           for p in self.pieces]
        return d
