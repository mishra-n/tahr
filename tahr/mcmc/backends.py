"""Batched log-posterior backends + the jax→numpy model freezer.

Backends implement ``__call__((B, n)) -> (B,)`` and ``close()``:

- :class:`JitVmapBackend` — the classic single-process ``jit(vmap(...))``
  (walkers effectively serialized on CPU; of order 100 evals/s on a
  22-parameter multi-ion problem).
- :class:`tahr.fastlike.NumpyPoolBackend` — a fork pool of single-threaded
  NumPy workers built from :func:`freeze_model_spec` (the measured route to
  using all cores: JAX worker processes each keep their own XLA thread pools
  and scaled worse than a single process).

``freeze_model_spec`` walks the pipeline in the canonical flat order, resolves
every sampled parameter by registry NAME (frozen ones become physical
constants), precomputes the continuum basis / LSF constants, and — by default —
verifies the twin against the JAX log-posterior at ``y_init`` before returning
(the runtime guard against silent drift).
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from ..bijectors import bounded, log_bounded
from ..broadening import (
    FrozenBroadening, GroupedThermalBroadening, PerIonTotalBroadening,
    ThermalBroadening, TurbFractionBroadening,
)
from ..lsf import InstrumentLSF

__all__ = ["JitVmapBackend", "freeze_model_spec", "freeze_joint_model_spec",
           "make_pool_backend", "make_thread_backend"]

# wofz-vs-rewofz tolerance for the build-time parity check (measured ~0.1-0.2
# on a 22-parameter multi-ion log-posterior; generous margin, still far below any
# posterior width)
_VERIFY_ATOL = 2.0
# The twin's restricted marginal-column plan vs its full-grid chunked LSF (random O(1)
# inputs, entries O(1)): rounding is ~1e-16, so anything above this is a plan bug.
_COLUMN_PLAN_ATOL = 1e-12
# Same scale for the LSF of the model at the likelihood rows (_SelLSF) vs the full operator.
_SEL_LSF_ATOL = 1e-12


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
        """No resources to release (present for the backend interface)."""
        pass


def _phys(spec_raw, lo, hi, uses_log):
    b = log_bounded if uses_log else bounded
    return float(b(jnp.asarray(spec_raw), lo, hi))


def _sorted_disjoint_chunks(starts, stops, n_wave, max_chunk_len):
    """The chunk layout every LSF builder produces (``_merge_overlapping_chunks``):
    sorted, disjoint, non-empty, inside the grid. The twin's exact reductions (eval
    pixels, column plan, m0 at likelihood rows) are derived for this layout only."""
    starts = np.asarray(starts, np.int64)
    stops = np.asarray(stops, np.int64)
    return bool(starts.size and not (
        np.any(starts < 0) or np.any(stops > n_wave) or np.any(stops <= starts)
        or np.any(stops - starts > max_chunk_len) or np.any(starts[1:] < stops[:-1])))


def _eval_pixels(sel, kernels, chunk_starts, chunk_stops, n_wave, max_chunk_len,
                 pad_mode, *, rule="reach"):
    """Full-grid pixels at which the twin evaluates τ and the continuum (chunked LSF).

    ``rule="reach"`` (default): the union, over every likelihood pixel ``p`` in chunk
    ``c``, of the inputs ``p``'s convolution output actually reads -- ``p + h - t`` for
    the chunk kernel's NONZERO taps ``t`` (kernels are symmetrically zero-padded to a
    common length, so a short kernel's zero taps read nothing), clipped to the chunk
    -- plus the chunk's last pixel in "edge" mode (the over-read fill source). For the
    sorted, disjoint chunks every builder produces, the twin's LSF (``_lsf_apply``,
    the JAX operator's mirror) reads a chunk's own pixels only, so the input anywhere
    else meets a zero tap or is never read: the log-posterior is unchanged, and a
    masked gap wider than the kernel between two fit windows of one chunk costs
    nothing. Likelihood pixels in no chunk are pass-through and stay at the 1.0
    scatter default, as on the JAX side (``AbsorptionPipeline._call_chunked``).

    ``rule="hull"``: the earlier, more conservative rule, kept for the bit-identity
    tests and before/after benchmarks -- one ``[min(sel) - k2, max(sel) + k2]`` hull per chunk
    across every masked gap, and the whole ``max_chunk_len`` window of a chunk whose
    slice overruns the grid (a rule from when the LSF clamped; it now pads). Also the
    fallback for a chunk layout that is not sorted and disjoint."""
    sel = np.asarray(sel, np.int64)
    edge = pad_mode == "edge"
    keep = []
    if rule == "reach" and _sorted_disjoint_chunks(chunk_starts, chunk_stops, n_wave,
                                                   max_chunk_len):
        h = (kernels.shape[1] - 1) // 2
        for c in range(chunk_starts.shape[0]):
            st, sp = int(chunk_starts[c]), int(chunk_stops[c])
            m = sel[(sel >= st) & (sel < sp)]
            if m.size == 0:
                continue
            nz = np.flatnonzero(kernels[c] != 0.0)
            if nz.size:
                # output p reads input p + h - t for nonzero taps t in [nz[0], nz[-1]]
                mark = np.zeros(sp - st + 1, np.int64)
                np.add.at(mark, np.clip(m + h - int(nz[-1]), st, sp) - st, 1)
                np.add.at(mark, np.clip(m + h - int(nz[0]) + 1, st, sp) - st, -1)
                keep.append(st + np.flatnonzero(np.cumsum(mark)[:-1] > 0))
            if edge:
                keep.append(np.asarray([sp - 1], np.int64))
    elif rule in ("reach", "hull"):
        k2 = kernels.shape[1] // 2
        for c in range(chunk_starts.shape[0]):
            start, stop = int(chunk_starts[c]), int(chunk_stops[c])
            if start < 0 or start + max_chunk_len > n_wave:
                # this chunk's fixed-size slice overruns the grid (the hull rule
                # dates from a clamping LSF): keep its whole window rather than
                # reasoning about the shift
                sc = min(max(start, 0), n_wave - max_chunk_len)
                keep.append(np.arange(sc, sc + max_chunk_len, dtype=np.int64))
                continue
            m = sel[(sel >= start) & (sel < stop)]
            if m.size == 0:
                continue
            lo = max(start, int(m.min()) - k2)
            hi = min(stop, int(m.max()) + k2 + 1)
            keep.append(np.arange(lo, hi, dtype=np.int64))
            if edge:
                keep.append(np.asarray([stop - 1], np.int64))
    else:
        raise ValueError(f"unknown eval_set rule {rule!r} (expected 'reach' or 'hull')")
    return np.unique(np.concatenate(keep)) if keep else np.zeros(0, np.int64)


def freeze_model_spec(problem, pipeline, spectrum, windows, *, verify=True,
                      piece_offset=0, marginal="problem", require_all=True,
                      eval_set="reach"):
    """Build a :class:`tahr.fastlike.FrozenModelSpec` twin of ``problem``.

    ``problem`` must be the ``SamplingProblem`` built from ``pipeline`` (same
    priors/ordering/marginalization flags). Raises ``NotImplementedError`` when a
    sampled parameter is not represented in the twin. Every continuum shape is
    covered (marginalized or sampled coefficients, frozen or sampled knot
    locations). GroupedThermalBroadening is covered (one T per ion group, shared
    b_other), sampled in its native (log T, b_other) coordinates.

    ``piece_offset``, ``marginal`` and ``require_all`` serve
    :func:`freeze_joint_model_spec`, which freezes one dataset VIEW of a
    :class:`tahr.JointPipeline` at a time: the view's pieces carry global numbers
    starting at ``piece_offset``, ``marginal`` is that dataset's own marginal
    block (or None), and the all-parameters-consumed check moves to the union.

    Fitted wavelength offsets ARE covered: each collapses to a static boolean mask
    over the eval grid (the range test is on observed wavelength) plus one scalar,
    so they cost the twin nothing per step.

    ``eval_set`` picks the chunked-LSF evaluation pixels (:func:`_eval_pixels`):
    "reach" (default) or the earlier "hull" rule (tests / benchmarks only).
    """
    from ..fastlike.spec import (AbsorberSpec, FrozenModelSpec,
                                 MarginalContinuumSpec, WaveOffsetSpec)

    names = problem.param_names
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    consumed: set[str] = set()

    def src(name, frozen_physical):
        i = name_to_idx.get(name)
        if i is not None:
            consumed.add(name)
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
                                  _phys(br.f_turb_raw, br.f_turb_lo, br.f_turb_hi, False)),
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
            bk, bd = "grouped_thermal", {
                "T_srcs": tuple(
                    src(f"absorber_{i}_T_group{k}",
                        _phys(br.T_raw_per_group[k], br.T_lo_per_group[k], br.T_hi_per_group[k], True))
                    for k in range(len(br.T_lo_per_group))),
                "b_other_src": src(f"absorber_{i}_b_other",
                                   _phys(br.b_other_raw, br.b_other_lo, br.b_other_hi, False)),
                "ion_to_group": np.asarray(br.ion_to_group_idx, np.int64),
            }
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
    # same pixel selection as the JAX likelihood: in a window AND finite sigma > 0
    from .problem import likelihood_pixel_mask
    mask = likelihood_pixel_mask(spectrum, windows)
    sel = np.flatnonzero(mask)
    flux_sel = np.asarray(spectrum.flux, np.float64)[sel]
    inv_var_sel = 1.0 / np.asarray(spectrum.sigma, np.float64)[sel] ** 2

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
        # masked pixels, so τ/continuum are evaluated only where an LSF output at
        # a masked pixel can read them (see _eval_pixels). All other chunk pixels
        # keep the scatter default (1.0), which only meets zero kernel taps. This
        # is what makes the twin several times cheaper per eval than evaluating
        # every chunk pixel (which the JAX side does), at zero change to the
        # log-posterior.
        eval_idx = _eval_pixels(sel, kernels, chunk_starts, chunk_stops, n_wave,
                                max_chunk_len, pad_mode, rule=eval_set)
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
    marg = problem.extras.get("marginal") if marginal == "problem" else marginal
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
            gpi = piece_offset + pi                 # global piece number
            loc_src = tuple(src(f"continuum_{gpi}_loc{k}", positions[k])
                            for k in range(len(piece.knot_loc_raw)))
            if marg is None:
                coef_vals = np.asarray(bounded(
                    piece.knot_coef_raw, float(piece.coef_bounds[0]),
                    float(piece.coef_bounds[1])))
                coef_src = tuple(src(f"continuum_{gpi}_coef{k}", coef_vals[k])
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

    # --- wave offsets --------------------------------------------------------
    # The range test is on the OBSERVED wavelength, which is static, so resolve each
    # offset to a boolean mask over the eval grid once, here. Inclusive bounds and
    # multiplicative composition both mirror tahr/waveoffset.py.
    wave_offset_specs = []
    for i, off in enumerate(getattr(pipeline, "wave_offsets", ()) or ()):
        dv_src = src(off.name, _phys(off.dv_raw, off.dv_lo, off.dv_hi, False))
        mask = (wave_eval >= float(off.lo_aa)) & (wave_eval <= float(off.hi_aa))
        wave_offset_specs.append(WaveOffsetSpec(dv_src=dv_src, mask=mask))

    # Every sampled parameter must be wired into the twin. Without this check a
    # component the freezer does not know about is silently ignored: the twin's
    # y-vector still has the right length, the build-time verify passes because it
    # only probes y_init (where a new parameter is typically at its no-op value),
    # and the sampler then explores a coordinate that does not affect the likelihood.
    missing = [nm for nm in names if nm not in consumed]
    if missing and require_all:
        raise NotImplementedError(
            f"fastlike: {len(missing)} sampled parameter(s) are not represented in "
            f"the twin: {missing[:6]}{'...' if len(missing) > 6 else ''}. "
            "Use backend='jax' for this pipeline.")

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
        wave_offsets=tuple(wave_offset_specs),
        mode=mode, n_wave=n_wave, wave_eval=wave_eval, eval_idx=eval_idx,
        sel_full=sel, flux_sel=flux_sel, inv_var_sel=inv_var_sel,
        kernels=kernels, chunk_starts=chunk_starts, chunk_stops=chunk_stops,
        max_chunk_len=max_chunk_len, pad_mode=pad_mode,
        absorbers=tuple(absorbers), continuum=cont_spec,
        derived_broadening=tuple(getattr(problem, "derived_broadening", ())),
        meta={"n_absorbers": len(absorbers), "consumed": frozenset(consumed)})

    _check_column_plan(spec)
    _check_sel_lsf(spec)
    _check_fused_tau(spec, problem.y_init)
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


def _check_column_plan(spec):
    """One-time self-check of the twin's restricted marginal-column plan.

    ``NumpyLogPosterior.check_column_plan`` compares the plan with the full-grid chunked
    LSF on random inputs. The build-time verify below only probes y_init against JAX with
    a 2-nat tolerance, which a subtle plan error in an untested chunk geometry could pass;
    this check is exact. On a mismatch the spec is pinned to the full-grid column path
    (``spec.meta["restrict_columns"] = False``, read by every twin built from it, pool
    workers included) and a RuntimeWarning says so; the verify then checks that path.
    Records the deviation in ``spec.meta["column_plan_check"]``."""
    from ..fastlike.model import NumpyLogPosterior
    twin = NumpyLogPosterior(spec, restrict_columns=True, fused_tau=False, sel_lsf=False)
    if twin._col_plan is None:
        return
    dev = twin.check_column_plan()
    spec.meta["column_plan_check"] = dev
    if not dev <= _COLUMN_PLAN_ATOL:                      # NaN fails too
        spec.meta["restrict_columns"] = False
        warnings.warn(
            f"fastlike: the restricted marginal-column plan disagrees with the full-grid "
            f"LSF by {dev:.3g} (> {_COLUMN_PLAN_ATOL}) on this spec; falling back to the "
            "full-grid column path (correct, slower). Please report this geometry.",
            RuntimeWarning, stacklevel=3)


def _check_sel_lsf(spec):
    """One-time self-check of the twin's LSF-at-the-likelihood-rows operator (m0 on the
    marginal path, the whole model otherwise) against the full chunked LSF
    (``NumpyLogPosterior.check_sel_lsf``: random O(1) eval-pixel values, exact to
    rounding). On a mismatch the spec is pinned to the full operator
    (``spec.meta["sel_lsf"] = False``, read by every twin built from it, pool workers
    included) with a RuntimeWarning; the verify then checks that path. Records
    ``spec.meta["sel_lsf_check"]``."""
    from ..fastlike.model import NumpyLogPosterior
    twin = NumpyLogPosterior(spec, restrict_columns=False, fused_tau=False, sel_lsf=True)
    if twin._sel_lsf is None:
        return
    dev = twin.check_sel_lsf()
    spec.meta["sel_lsf_check"] = dev
    if not dev <= _SEL_LSF_ATOL:                          # NaN fails too
        spec.meta["sel_lsf"] = False
        warnings.warn(
            f"fastlike: the LSF at the likelihood rows disagrees with the full chunked LSF "
            f"by {dev:.3g} (> {_SEL_LSF_ATOL}) on this spec; falling back to the full "
            "operator (correct, slower). Please report this geometry.",
            RuntimeWarning, stacklevel=3)


def _check_fused_tau(spec, y_init, n_jitter=2, seed=0):
    """One-time check of the fused optical-depth kernel on THIS spec's lines and pixels.

    exp(-tau) from :func:`tahr.fastlike.voigt.tau_fused` vs the per-absorber reference
    path at y_init and ``n_jitter`` points around it (rounding-level agreement; a wrong
    inner range or branch would be > 1e-7). On a mismatch the spec is pinned to the
    reference path (``spec.meta["fused_tau"] = False``, read by every twin built from it,
    pool workers included) with a RuntimeWarning. Records ``spec.meta["fused_tau_check"]``.
    No-op when the kernel is unavailable (no numba / TAHR_FASTLIKE_VOIGT=wofz)."""
    from ..fastlike.model import NumpyLogPosterior
    from ..fastlike.voigt import FUSED_TAU_ATOL, fused_tau_available
    if not fused_tau_available():
        return
    twin = NumpyLogPosterior(spec, restrict_columns=False, fused_tau=True, sel_lsf=False)
    y0 = np.asarray(y_init, np.float64)
    rng = np.random.default_rng(seed)
    dev = 0.0
    for y in [y0] + [y0 + 0.5 * rng.standard_normal(y0.shape) for _ in range(n_jitter)]:
        x, _ = twin._y_to_x_and_logjac(y)
        e_f, e_r = twin._absorption(x), twin._absorption_reference(x)
        d = np.where(np.isnan(e_f) & np.isnan(e_r), 0.0, np.abs(e_f - e_r))
        dev = max(dev, float(np.max(d)) if d.size else 0.0)
    spec.meta["fused_tau_check"] = dev
    if not dev <= FUSED_TAU_ATOL:                         # NaN fails too
        spec.meta["fused_tau"] = False
        warnings.warn(
            f"fastlike: the fused optical-depth kernel disagrees with the reference path "
            f"by {dev:.3g} (> {FUSED_TAU_ATOL}) on this spec; falling back to the "
            "reference path (correct, slower). Please report this spec.",
            RuntimeWarning, stacklevel=3)


def freeze_joint_model_spec(problem, pipeline, spectra, windows_list, *, verify=True,
                            eval_set="reach"):
    """NumPy twin of a :class:`tahr.JointPipeline` problem: one frozen spec per
    dataset view, summed by :class:`tahr.fastlike.model.JointNumpyLogPosterior`.

    Every view shares the problem's parameter vector, so each per-dataset spec
    reads the GLOBAL x (absorbers, its own continuum pieces, its offsets) with no
    gather step; the transforms/priors are problem-level and identical across
    specs. Verified against the joint JAX log-posterior at ``y_init``."""
    from ..fastlike.spec import JointFrozenSpec

    marg = problem.extras.get("marginal")
    per = (marg or {}).get("per_dataset") or [None] * pipeline.n_datasets
    offs = pipeline.piece_offsets()
    specs, consumed = [], set()
    for k in range(pipeline.n_datasets):
        sk = freeze_model_spec(problem, pipeline.view(k), spectra[k], windows_list[k],
                               verify=False, piece_offset=offs[k], marginal=per[k],
                               require_all=False, eval_set=eval_set)
        consumed |= set(sk.meta["consumed"])
        specs.append(sk)
    missing = [nm for nm in problem.param_names if nm not in consumed]
    if missing:
        raise NotImplementedError(
            f"fastlike: {len(missing)} sampled parameter(s) are not represented in "
            f"the joint twin: {missing[:6]}{'...' if len(missing) > 6 else ''}. "
            "Use backend='jax' for this pipeline.")
    spec = JointFrozenSpec(specs=tuple(specs), n_params=int(problem.n_params),
                           labels=tuple(pipeline.labels))
    if verify:
        from ..fastlike.model import JointNumpyLogPosterior
        y0 = np.asarray(problem.y_init, np.float64)
        lp_np = float(JointNumpyLogPosterior(spec)(y0))
        lp_jax = float(problem.log_posterior_from_y(jnp.asarray(y0)))
        if not np.isfinite(lp_np) or abs(lp_np - lp_jax) > _VERIFY_ATOL:
            raise RuntimeError(
                f"freeze_joint_model_spec: twin/JAX mismatch at y_init "
                f"({lp_np:.6f} vs {lp_jax:.6f}, |Δ|={abs(lp_np - lp_jax):.3g} "
                f"> {_VERIFY_ATOL}); use backend='jax' and report this")
        spec.meta["verify_abs_diff"] = abs(lp_np - lp_jax)
    return spec


def _freeze_any(problem, pipeline, spectrum, windows, verify=True):
    from ..joint import as_dataset_lists, is_joint
    if is_joint(pipeline):
        spectra, wins = as_dataset_lists(pipeline, spectrum, windows)
        return freeze_joint_model_spec(problem, pipeline, spectra, wins, verify=verify)
    return freeze_model_spec(problem, pipeline, spectrum, windows, verify=verify)


def make_pool_backend(problem, pipeline, spectrum, windows, *,
                      n_processes=None, verify=True):
    """freeze + pool in one call; raises NotImplementedError for unsupported shapes."""
    from ..fastlike.pool import NumpyPoolBackend
    return NumpyPoolBackend(_freeze_any(problem, pipeline, spectrum, windows, verify),
                            n_processes=n_processes)


def make_thread_backend(problem, pipeline, spectrum, windows, *, n_threads=None, voigt=None,
                        self_check=True):
    """The compiled likelihood of :mod:`tahr.fastlike.batch` on threads, for one or several datasets.

    It is compared with the NumPy twin at ``y_init`` and two points around it before it is returned
    (``LikelihoodMismatch`` if they differ by more than rounding), and again at random points while it runs
    (``self_check``). Raises ``NotImplementedError`` for models it does not cover."""
    import os

    from ..fastlike.selfcheck import ThreadBackend
    spec = _freeze_any(problem, pipeline, spectrum, windows)
    y0 = np.asarray(problem.y_init, np.float64)
    near = y0 + 0.3 * np.random.default_rng(0).standard_normal((2, y0.size))
    return ThreadBackend(spec, int(n_threads or os.cpu_count() or 1), voigt=voigt,
                         y_check=np.concatenate([y0[None], near]), self_check=self_check)
