"""Batched log-posterior backends + the jax→numpy model freezer.

Backends implement ``__call__((B, n)) -> (B,)`` and ``close()``:

- :class:`JitVmapBackend` — the classic single-process ``jit(vmap(...))``
  (walkers effectively serialized on CPU; ~90-100 evals/s on the GTO problem).
- :class:`tahr.fastlike.NumpyPoolBackend` — a fork pool of single-threaded
  NumPy workers built from :func:`freeze_model_spec` (the measured route to
  using all cores; see [private notes]).

``freeze_model_spec`` walks the pipeline in the canonical flat order, resolves
every sampled parameter by registry NAME (frozen ones become physical
constants), precomputes the continuum basis / LSF constants, and — by default —
verifies the twin against the JAX log-posterior at ``y_init`` before returning
(the runtime guard against silent drift).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..bijectors import bounded, log_bounded
from ..broadening import (
    FrozenBroadening, GroupedThermalBroadening, PerIonTotalBroadening,
    ThermalBroadening, TurbFractionBroadening,
)
from ..lsf import InstrumentLSF

__all__ = ["JitVmapBackend", "freeze_model_spec", "make_pool_backend"]

# wofz-vs-rewofz tolerance for the build-time parity check (measured ~0.1-0.2
# on the 22-param GTO log-posterior; generous margin, still far below any
# posterior width)
_VERIFY_ATOL = 2.0


class JitVmapBackend:
    """Single-process ``jit(vmap(log_posterior))`` (optionally pmap-sharded)."""

    def __init__(self, logpost, n_params: int):
        self.n_params = n_params
        n_dev = jax.local_device_count()
        if n_dev <= 1:
            vmapped = jax.jit(jax.vmap(logpost))
            self._fn = lambda yb: np.asarray(vmapped(jnp.asarray(yb)))
        else:
            pmapped = jax.pmap(lambda yb: jax.vmap(logpost)(yb))

            def _fn(y_batch):
                y_batch = np.asarray(y_batch)
                B = y_batch.shape[0]
                per = -(-B // n_dev)
                pad = n_dev * per - B
                if pad:
                    y_batch = np.concatenate(
                        [y_batch, np.repeat(y_batch[-1:], pad, axis=0)], axis=0)
                out = np.asarray(pmapped(jnp.asarray(
                    y_batch.reshape(n_dev, per, self.n_params))))
                return out.reshape(-1)[:B]

            self._fn = _fn

    def __call__(self, y_batch):
        return self._fn(y_batch)

    def close(self):
        pass


def _phys(spec_raw, lo, hi, uses_log):
    b = log_bounded if uses_log else bounded
    return float(b(jnp.asarray(spec_raw), lo, hi))


def freeze_model_spec(problem, pipeline, spectrum, windows, *, verify=True):
    """Build a :class:`tahr.fastlike.FrozenModelSpec` twin of ``problem``.

    ``problem`` must be the ``SamplingProblem`` built from ``pipeline`` (same
    priors/ordering/marginalization flags). Raises ``NotImplementedError`` for
    shapes the twin does not cover: GroupedThermalBroadening, a non-marginalized
    continuum, or sampled knot locations.
    """
    from ..fastlike.spec import AbsorberSpec, FrozenModelSpec, MarginalContinuumSpec

    names = problem.param_names
    name_to_idx = {nm: i for i, nm in enumerate(names)}

    def src(name, frozen_physical):
        i = name_to_idx.get(name)
        if i is not None:
            return ("x", int(i))
        return ("const", float(frozen_physical))

    # --- absorbers -----------------------------------------------------------
    absorbers = []
    for i, a in enumerate(pipeline.absorbers):
        N_src = tuple(
            src(f"absorber_{i}_N_{ion}",
                _phys(a.N_raw_per_ion[j], a.N_lo_per_ion[j], a.N_hi_per_ion[j], True))
            for j, ion in enumerate(a.distinct_ions))
        v_src = src(f"absorber_{i}_v", _phys(a.v_raw, a.v_lo, a.v_hi, False))
        br = a.broadening
        if isinstance(br, ThermalBroadening):
            bk, bd = "thermal", {
                "T_src": src(f"absorber_{i}_T", _phys(br.T_raw, br.T_lo, br.T_hi, True)),
                "b_other_src": src(f"absorber_{i}_b_other",
                                   _phys(br.b_other_raw, br.b_other_lo, br.b_other_hi, False)),
            }
        elif isinstance(br, TurbFractionBroadening):
            bk, bd = "turb_frac", {
                "b_ref_src": src(f"absorber_{i}_b_ref",
                                 _phys(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi, False)),
                "f_turb_src": src(f"absorber_{i}_f_turb",
                                  _phys(br.f_turb_raw, 0.0, 1.0, False)),
                "ref_mass_amu": float(br.ref_mass_amu),
            }
        elif isinstance(br, PerIonTotalBroadening):
            bk, bd = "per_ion_total", {
                "b_src": tuple(
                    src(f"absorber_{i}_b_{ion}",
                        _phys(br.b_raw_per_ion[j], br.b_lo_per_ion[j],
                              br.b_hi_per_ion[j], False))
                    for j, ion in enumerate(a.distinct_ions)),
            }
        elif isinstance(br, FrozenBroadening):
            bk, bd = "frozen", {"b_kms": float(br.b_kms)}
        elif isinstance(br, GroupedThermalBroadening):
            raise NotImplementedError(
                "fastlike: GroupedThermalBroadening is not supported yet "
                "(use backend='jax' for this pipeline)")
        else:
            raise NotImplementedError(f"fastlike: unknown broadening {type(br).__name__}")
        absorbers.append(AbsorberSpec(
            z=float(a.z),
            lam0_aa=np.asarray(a.line_lam0_aa, np.float64),
            gamma_hz=np.asarray(a.line_gamma_hz, np.float64),
            fosc=np.asarray(a.line_f, np.float64),
            mass_amu=np.asarray(a.line_mass_amu, np.float64),
            ion_idx=np.asarray(a.line_ion_idx, np.int64),
            N_src=N_src, v_src=v_src, broadening_kind=bk, broadening=bd))

    # --- data / geometry -----------------------------------------------------
    wave = np.asarray(spectrum.wave_aa, np.float64)
    n_wave = int(wave.shape[0])
    mask = np.asarray(windows.to_pixel_mask(spectrum.wave_aa), bool)
    sel = np.flatnonzero(mask)
    sigma = np.asarray(spectrum.sigma, np.float64)
    sigma_clean = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 1.0)
    flux_sel = np.asarray(spectrum.flux, np.float64)[sel]
    inv_var_sel = 1.0 / sigma_clean[sel] ** 2

    use_chunked = isinstance(pipeline.lsf, InstrumentLSF)
    if use_chunked:
        lsf = pipeline.lsf
        mode = "chunked"
        kernels = np.asarray(lsf.kernels, np.float64)
        chunk_starts = np.asarray(lsf.chunk_starts, np.int64)
        chunk_stops = np.asarray(lsf.chunk_stops, np.int64)
        max_chunk_len = int(lsf.max_chunk_len)
        pad_mode = str(lsf.pad_mode)
        # EXACT evaluation reduction: the likelihood reads the model only at
        # masked pixels, and a chunk's convolution output at pixel p reads
        # inputs within kernel_halfwidth of p (inside the chunk data range) —
        # so τ/continuum need evaluating only on the mask dilated by the
        # kernel half-width (plus each chunk's last pixel, the "edge" fill
        # source). All other chunk pixels keep the scatter default (1.0),
        # which only affects convolution outputs that the likelihood never
        # reads. This is what makes the twin ~5-7x cheaper per eval than
        # evaluating every chunk pixel (which the JAX side does), at zero
        # change to the log-posterior.
        k2 = kernels.shape[1] // 2
        keep = []
        for c in range(chunk_starts.shape[0]):
            start, stop = int(chunk_starts[c]), int(chunk_stops[c])
            if start < 0 or start + max_chunk_len > n_wave:
                # this chunk's fixed-size slice clamps (window shifts) — keep
                # its whole window rather than reasoning about the shift
                sc = min(max(start, 0), n_wave - max_chunk_len)
                keep.append(np.arange(sc, sc + max_chunk_len, dtype=np.int64))
                continue
            m = sel[(sel >= start) & (sel < stop)]
            if m.size == 0:
                continue
            lo = max(start, int(m.min()) - k2)
            hi = min(stop, int(m.max()) + k2 + 1)
            keep.append(np.arange(lo, hi, dtype=np.int64))
            if pad_mode == "edge":
                keep.append(np.asarray([stop - 1], np.int64))
        eval_idx = np.unique(np.concatenate(keep)) if keep else np.zeros(0, np.int64)
        wave_eval = wave[eval_idx]
    else:
        mode = "identity"
        eval_idx = None
        wave_eval = wave[sel]
        kernels = chunk_starts = chunk_stops = None
        max_chunk_len = 0
        pad_mode = "constant"

    # --- continuum (general: marginalized or sampled coefficients; locations
    # sampled — as ordered-group PHYSICAL positions in x — or frozen) ----------
    marg = problem.extras.get("marginal")
    cont_spec = None
    if pipeline.continuum is not None:
        from ..bijectors import monotone_increasing
        from ..fastlike.spec import ContinuumSpec, PieceSpec

        pieces = []
        c0_eval = np.ones(wave_eval.shape[0])
        for pi, piece in enumerate(pipeline.continuum.pieces):
            dom_lo, dom_hi = (float(v) for v in piece._domain_aa())
            positions = np.asarray(monotone_increasing(
                piece.knot_loc_raw, dom_lo, dom_hi, anchor_edges=False))
            loc_src = tuple(src(f"continuum_{pi}_loc{k}", positions[k])
                            for k in range(len(piece.knot_loc_raw)))
            if marg is None:
                coef_vals = np.asarray(bounded(
                    piece.knot_coef_raw, float(piece.coef_bounds[0]),
                    float(piece.coef_bounds[1])))
                coef_src = tuple(src(f"continuum_{pi}_coef{k}", coef_vals[k])
                                 for k in range(len(piece.knot_coef_raw)))
            else:
                coef_src = None
            in_dom = (wave_eval >= dom_lo) & (wave_eval <= dom_hi)
            c0_eval -= in_dom.astype(float)
            if use_chunked:
                p_lo = int(np.searchsorted(wave, dom_lo, side="left"))
                p_hi = int(np.searchsorted(wave, dom_hi, side="right"))
                cids = np.flatnonzero(
                    (chunk_starts < p_hi) & (chunk_stops > p_lo)).astype(np.int64)
            else:
                cids = np.zeros(0, np.int64)
            pieces.append(PieceSpec(
                dom_lo=dom_lo, dom_hi=dom_hi, bc_type=str(piece.bc_type),
                anchor_edges=bool(piece.anchor_edges), loc_src=loc_src,
                coef_src=coef_src, eval_sel=np.flatnonzero(in_dom),
                chunk_ids=cids))
        lsf_base_full = (np.asarray(pipeline.lsf(jnp.zeros(n_wave)))
                         if use_chunked else None)
        cont_spec = ContinuumSpec(
            pieces=tuple(pieces), marginal=marg is not None, c0_eval=c0_eval,
            mu=(np.asarray(marg["mu"], np.float64) if marg else None),
            sigma_c=(np.asarray(marg["sigma_c"], np.float64) if marg else None),
            lsf_base_full=lsf_base_full,
            coef_names=tuple(marg["coef_names"]) if marg else ())

    from ..fastlike.spec import FrozenModelSpec as _FMS
    spec = _FMS(
        n_params=int(problem.n_params), param_names=tuple(names),
        lo_axis=np.asarray(problem.lo_axis, np.float64),
        hi_axis=np.asarray(problem.hi_axis, np.float64),
        axis_log=np.asarray(problem.axis_log, bool),
        prior_log=np.asarray(problem.prior_log, bool),
        ordered_groups=tuple(
            (np.asarray(g.indices, np.int64), float(g.lo), float(g.hi))
            for g in problem.ordered_groups),
        mode=mode, n_wave=n_wave, wave_eval=wave_eval, eval_idx=eval_idx,
        sel_full=sel, flux_sel=flux_sel, inv_var_sel=inv_var_sel,
        kernels=kernels, chunk_starts=chunk_starts, chunk_stops=chunk_stops,
        max_chunk_len=max_chunk_len, pad_mode=pad_mode,
        absorbers=tuple(absorbers), continuum=cont_spec,
        meta={"n_absorbers": len(absorbers)})

    if verify:
        from ..fastlike.model import NumpyLogPosterior
        twin = NumpyLogPosterior(spec)
        y0 = np.asarray(problem.y_init, np.float64)
        lp_np = float(twin(y0))
        lp_jax = float(problem.log_posterior_from_y(jnp.asarray(y0)))
        if not np.isfinite(lp_np) or abs(lp_np - lp_jax) > _VERIFY_ATOL:
            raise RuntimeError(
                f"freeze_model_spec: twin/JAX mismatch at y_init "
                f"({lp_np:.6f} vs {lp_jax:.6f}, |Δ|={abs(lp_np - lp_jax):.3g} "
                f"> {_VERIFY_ATOL}); the model contains a shape the twin "
                "mis-replicates — use backend='jax' and report this")
        spec.meta["verify_abs_diff"] = abs(lp_np - lp_jax)
    return spec


def make_pool_backend(problem, pipeline, spectrum, windows, *,
                      n_processes=None, verify=True):
    """freeze + pool in one call; raises NotImplementedError for unsupported shapes."""
    from ..fastlike.pool import NumpyPoolBackend
    spec = freeze_model_spec(problem, pipeline, spectrum, windows, verify=verify)
    return NumpyPoolBackend(spec, n_processes=n_processes)
