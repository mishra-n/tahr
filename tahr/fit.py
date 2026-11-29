"""Levenberg-Marquardt least-squares fitting + covariance + physical-parameter summary.

The fit operates in the unconstrained (raw) parameter space — bijectors carry raw
values to physical space inside the model's forward pass. The :class:`FitResult`
covariance is computed in raw space; :func:`physical_summary` converts to physical
σ via the bijector Jacobian.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import scipy.linalg

from ._params import walk_param_specs
from .bijectors import bounded, bounded_inv, log_bounded
from .joint import all_continuum_pieces, as_dataset_lists, has_continuum, is_joint
from .pipeline import AbsorptionPipeline
from .spectrum import Spectrum
from .windows import LineWindowSet

__all__ = ["FitResult", "least_squares_fit", "physical_summary"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitResult:
    """Outcome of a Levenberg-Marquardt fit.

    Attributes
    ----------
    pipeline : AbsorptionPipeline
        The fitted pipeline (parameters substituted at the LM optimum).
    jacobian : ndarray, shape ``(n_rows, n_params)``
        Forward-mode Jacobian of the *weighted* residual at the optimum. The
        first rows correspond to spectrum pixels (in the un-masked order) and
        columns to the flat raw-parameter vector. Extra rows are APPENDED after
        the pixels when the residual carries penalty terms: the Gaussian prior on
        the continuum coefficients under ``marginalize_continuum=True``, and one
        row per component pair for each entry of ``constraints=``. So ``n_rows``
        equals the pixel count only for an unconstrained, non-VarPro fit.
    residuals : ndarray or None
        Final residuals (weighted).
    n_steps : int
        Number of LM iterations.
    converged : bool
        Whether ANY of the three convergence criteria fired before max_steps.
        ``False`` means max_steps was reached.
    termination_reason : str
        Which criterion fired: ``"cauchy"`` (optimistix's per-element y/f step),
        ``"ftol"`` (relative cost change), ``"gtol"`` (max-norm gradient),
        or ``"max_steps"``. See :func:`least_squares_fit` for definitions.
    final_loss : float
        ``0.5 * sum(residuals**2)`` at the fitted parameters.
    cov_raw : ndarray, shape ``(n_params, n_params)``
        Covariance in raw parameter space, computed from ``pinv(J.T @ J)``.
    free_param_paths : tuple
        equinox tree paths to each free parameter leaf (debug aid).
    """

    pipeline: AbsorptionPipeline
    jacobian: np.ndarray
    residuals: np.ndarray
    n_steps: int
    converged: bool
    cov_raw: np.ndarray
    free_param_paths: tuple
    termination_reason: str = "max_steps"
    final_loss: float = float("nan")
    # VarPro (marginalize_continuum=True) extras: the continuum knot coefficients
    # are solved exactly per iteration instead of being LM parameters. ``hat``/
    # ``cov`` are the (unclipped) conditional solution and covariance at the
    # optimum; the returned pipeline stores the clipped-into-bounds equivalent.
    marginalized_continuum: bool = False
    continuum_coef_hat: np.ndarray | None = None
    continuum_coef_cov: np.ndarray | None = None
    continuum_coef_names: tuple = ()


def _default_filter(leaf) -> bool:
    return eqx.is_inexact_array(leaf)


def _apply_absorber_freezes(filter_spec, pipeline):
    """Set each absorber's frozen ``*_raw`` leaves to False in ``filter_spec``.

    Driven from the canonical parameter specs (:mod:`tahr._params`): a leaf is
    masked when its ``freeze_key`` is in that absorber's ``frozen_params``. Specs
    that share one array leaf (e.g. per-ion N) resolve to the same node and are
    deduplicated so the leaf is masked exactly once.
    """
    seen: set[int] = set()
    selectors = []
    for i, absorber in enumerate(pipeline.absorbers):
        frozen = absorber.frozen_params
        if not frozen:
            continue
        for spec in absorber.param_specs(index=i, include_frozen=True):
            if spec.freeze_key is None or spec.freeze_key not in frozen:
                continue
            leaf_id = id(spec.select(pipeline))
            if leaf_id in seen:
                continue
            seen.add(leaf_id)
            selectors.append(spec.select)
    for sel in selectors:
        filter_spec = eqx.tree_at(sel, filter_spec, replace=False)
    return filter_spec


def _mask_continuum_coef_leaves(filter_spec, pipeline):
    """Set every continuum ``knot_coef_raw`` leaf to False in ``filter_spec``
    (used by VarPro: coefficients are solved linearly, not LM-optimized).

    The same leaves, in the same order, as the ``continuum_coef`` entries of
    :func:`walk_param_specs` (one per piece with at least one coefficient), selected
    directly: the specs also compute every parameter's current VALUE, eagerly, which
    the mask does not need."""
    continua = getattr(pipeline, "continua", None)
    if continua is None:
        mosaics = [(lambda p: p.continuum, pipeline.continuum)]
    else:
        mosaics = [(lambda p, k=k: p.continua[k], m) for k, m in enumerate(continua)]
    seen: set[int] = set()
    selectors = []
    for sel_mosaic, mosaic in mosaics:
        if mosaic is None:
            continue
        for j, piece in enumerate(mosaic.pieces):
            if len(piece.knot_coef_raw) == 0:
                continue
            def sel(p, sel_mosaic=sel_mosaic, j=j):
                return sel_mosaic(p).pieces[j].knot_coef_raw

            leaf_id = id(sel(pipeline))
            if leaf_id in seen:
                continue
            seen.add(leaf_id)
            selectors.append(sel)
    for sel in selectors:
        filter_spec = eqx.tree_at(sel, filter_spec, replace=False)
    return filter_spec


def _extract_paths(tree) -> tuple:
    """Return a tuple of jax.tree_util keypaths for leaves in ``tree``."""
    leaves_with_paths = jax.tree_util.tree_leaves_with_path(tree)
    return tuple(p for p, _ in leaves_with_paths)


def _flatten_trainable(trainable) -> jax.Array:
    """Flatten the trainable subtree to a single 1D parameter vector."""
    leaves = jax.tree_util.tree_leaves(trainable)
    flat_pieces = []
    for leaf in leaves:
        if leaf is None:
            continue
        flat_pieces.append(jnp.ravel(leaf))
    if not flat_pieces:
        return jnp.zeros((0,))
    return jnp.concatenate(flat_pieces)


def _flatten_trainable_np(trainable) -> np.ndarray:
    """:func:`_flatten_trainable` for concrete leaves, in NumPy: the same vector (a
    copy) without dispatching -- and on first use compiling -- eager XLA ops."""
    pieces = [np.ravel(np.asarray(L)) for L in jax.tree_util.tree_leaves(trainable)]
    return np.concatenate(pieces) if pieces else np.zeros((0,))


def _unflatten_trainable(flat: jax.Array, template):
    """Inverse of :func:`_flatten_trainable`."""
    leaves, treedef = jax.tree_util.tree_flatten(template)
    new_leaves = []
    offset = 0
    for leaf in leaves:
        if leaf is None:
            new_leaves.append(None)
            continue
        size = int(np.prod(leaf.shape))
        new_leaves.append(flat[offset : offset + size].reshape(leaf.shape))
        offset += size
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def _tree_max_abs(tree) -> float:
    """Max absolute value over all leaves of a pytree."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return 0.0
    return float(jnp.max(jnp.stack([jnp.max(jnp.abs(L)) for L in leaves])))


# Reason codes for the convergence loop, ordered by priority.
_REASON_CONTINUING = "continuing"
_REASON_CAUCHY = "cauchy"          # optimistix's per-element y/f step criterion
_REASON_FTOL = "ftol"              # relative cost change below ftol
_REASON_GTOL = "gtol"              # max-norm gradient below gtol
_REASON_MAX_STEPS = "max_steps"

# How the LM loop differentiates the residual. A module-level hook for tests and
# benchmarks; every mode runs the same LM algorithm on the same residual.
#   "auto"      -- block-sparse chain rule through tau where eligible (every dataset
#                  has a restricted plan, no reparameterizing constraint), else
#                  "dense". The default.
#   "dense"     -- dense-Jacobian custom_jvp (_dense_jacobian); J, the residual and
#                  the VarPro ĉ are read from the final solver state.
#   "linearize" -- the previous implementation, kept as the reference: optimistix
#                  linearizes the full model every iteration (its saved intermediates
#                  ride in the while-loop carry) and J / residual / ĉ are re-evaluated
#                  eagerly after the loop.
_LM_JACOBIAN = "auto"

# What the cached LM program (_LMProgram) compiles in as constants. A module-level hook,
# like _LM_JACOBIAN.
#   True  -- the data (weights, flux, continuum prior), the pipeline's non-trainable
#            arrays (frozen leaves, the VarPro-held coefficients) and max_steps / ftol /
#            gtol are compile-time constants, exactly as in the uncached code, and the
#            program is keyed on their CONTENT: bit-identical to it. Only the initial
#            parameters are an argument (that is bit-exact too). The default.
#   False -- they are arguments as well, so one program also serves other data on the
#            same pixels, other frozen values and other settings. XLA generates
#            different code for a parameter than for a constant, though: the fit then
#            moves at the rounding level (relative changes of 1e-13 to 1e-10, i.e.
#            ~1e-11 sigma, on real multi-ion fits), same steps.
_LM_BAKE = True


def least_squares_fit(
    pipeline: AbsorptionPipeline,
    spectrum: Spectrum,
    windows: LineWindowSet,
    *,
    solver: optx.AbstractLeastSquaresSolver | None = None,
    max_steps: int = 200,
    rtol: float = 1e-7,
    atol: float = 1e-7,
    ftol: float = 1e-5,
    gtol: float = 1e-7,
    norm: Callable | None = None,
    filter_fn=None,
    marginalize_continuum: bool = False,
    continuum_prior=None,
    constraints: Sequence = (),
) -> FitResult:
    """Fit ``pipeline`` to ``spectrum`` over ``windows`` via Levenberg-Marquardt.

    Convergence — the fit stops when **any** of the following criteria is met
    (scipy / MINPACK-style OR semantics, in contrast to optimistix's default
    cauchy-only AND semantics):

    1. **cauchy** (param + residual step) — optimistix's per-element check,
       parametrized by ``rtol``, ``atol``, and ``norm``.
    2. **ftol** (relative cost change) — ``|ΔL| < ftol · max(|L|, 1)``,
       where ``L = 0.5 · Σ residuals²``, checked at every iteration.
    3. **gtol** (gradient infinity norm) — ``‖∇L‖_∞ < gtol``, i.e. KKT optimality.

    All three are evaluated in a single JIT-compiled ``while_loop`` so the LM's
    trust-region / damping state is preserved across all iterations.

    Implementation (exact; see ``_LM_JACOBIAN``): the model is evaluated only where
    the residual reads it (:mod:`tahr.restricted`), and the residual is
    differentiated through a ``custom_jvp`` that forms the dense Jacobian directly --
    by the chain rule through the optical depth, one absorber at a time, wherever
    that applies. The loop therefore carries J (n_rows x n_params) instead of the
    model's whole linearization, and J, the residual and the VarPro ĉ at the optimum
    are read from the final solver state. The compiled loop is cached
    (``_LMProgram``), keyed on the fit's structure and -- by default, ``_LM_BAKE`` --
    on the content of the data, the frozen leaves and max_steps / ftol / gtol, which
    it compiles in as constants exactly as before. The initial parameters are an
    argument, so a later call that differs only in its start point (a refit, a retry
    from elsewhere) reuses the trace and the XLA executable instead of rebuilding them.

    Parameters
    ----------
    pipeline : AbsorptionPipeline
        Initial pipeline; its trainable parameters seed the optimization.
    spectrum : Spectrum
        Continuum-normalized observed spectrum with σ.
    windows : LineWindowSet
        Defines which pixels contribute to the loss (others get weight 0).

        For a :class:`tahr.JointPipeline`, pass a SEQUENCE of spectra and a
        sequence of window sets, one per dataset in label order. The residual is
        the concatenation of every dataset's block (pixels, then -- under VarPro --
        that dataset's continuum-prior rows), followed by the constraint rows once.
    solver : optimistix solver, optional
        If given, ``rtol``, ``atol``, and ``norm`` are ignored (the supplied
        solver's own tolerances apply). ``ftol``, ``gtol``, and the outer chunked
        termination loop still run.
    max_steps : int, default 200
        Hard cap on total LM iterations across all chunks.
    rtol, atol : float, default 1e-7
        Optimistix cauchy tolerances. The defaults approximate astropy's
        ``acc=1e-7`` → scipy ``xtol``. Make these tighter only if you need a
        truly stationary parameter vector (rarely useful with bijector-bounded
        parameters, which saturate near bounds).
    ftol : float, default 1e-5
        Relative cost-change threshold (scipy ``ftol`` analogue). This is the
        criterion that usually fires for bijector-bounded problems where the
        cauchy criterion in raw parameter space is too strict. The default is
        looser than scipy's ``1e-8`` because our LM doesn't have scipy's
        trust-region predicted-vs-actual ratio guard — at ``1e-5``, a per-step
        relative loss reduction of 1e-5 (≈ 0.04 chi² per step on a chi²≈4000
        fit) is considered "good enough". Tighten if you need stricter
        convergence; loosen to stop sooner on hard/underfit problems.
    gtol : float, default 1e-7
        Max-norm gradient threshold (scipy ``gtol`` analogue, KKT condition).
        Only fires when the fit is genuinely at a stationary point; for ill-
        conditioned LSQ problems ``ftol`` usually fires first.
    norm : Callable, optional
        Norm used by optimistix's cauchy criterion to reduce per-element scaled
        differences to a scalar. Defaults to ``optimistix.rms_norm`` — averaging,
        closer to scipy's behaviour than optimistix's default ``max_norm`` which
        lets one stuck parameter (e.g. an unconstrained T direction) veto
        convergence indefinitely.
    filter_fn : callable, optional
        Per-leaf trainability test. Default: every inexact-array leaf is
        trainable. Accepts either:

        * a callable applied to each leaf (default: ``equinox.is_inexact_array``), or
        * a same-structure pytree of booleans (e.g. constructed via
          ``jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)`` then patched
          with ``eqx.tree_at`` to mark specific leaves as frozen).

    Returns
    -------
    FitResult
        ``result.termination_reason`` records which of the four criteria fired.
    """
    if filter_fn is None:
        # Build a base filter where every inexact-array leaf is trainable, then
        # mask out leaves named by each absorber's frozen_params set.
        filter_fn = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
        filter_fn = _apply_absorber_freezes(filter_fn, pipeline)

    joint = is_joint(pipeline)
    if joint:
        spectra, windows_list = as_dataset_lists(pipeline, spectrum, windows)
    else:
        spectra, windows_list = [spectrum], [windows]

    if marginalize_continuum:
        # VarPro: continuum knot COEFFICIENTS leave the LM parameter vector (they
        # are solved exactly per iteration); knot LOCATIONS stay trainable.
        if not has_continuum(pipeline):
            raise ValueError("marginalize_continuum=True requires a pipeline with a continuum")
        # filter_fn may be a per-leaf predicate or a bool pytree matching the
        # pipeline (an eqx.Module pytree is itself callable, so test structure,
        # not callability).
        if (jax.tree_util.tree_structure(filter_fn)
                != jax.tree_util.tree_structure(pipeline)):
            filter_fn = jax.tree_util.tree_map(filter_fn, pipeline)
        filter_fn = _mask_continuum_coef_leaves(filter_fn, pipeline)

    def _weights_for(spec_, wins_):
        pixel_mask = wins_.to_pixel_mask(spec_.wave_aa)
        # Match legacy semantics: pixels with σ ≤ 0 (or NaN / inf) get weight 0,
        # *not* a huge weight from flooring σ. Legacy uses
        #   np.nan_to_num(1 / σ, nan=0, posinf=0, neginf=0); we use the equivalent
        # but more direct formulation.
        safe_sigma = np.where(
            np.isfinite(spec_.sigma) & (spec_.sigma > 0),
            spec_.sigma,
            np.inf,
        )
        return pixel_mask.astype(np.float64) / safe_sigma

    # Reparameterizing constraints (ColumnRank) store SEEDS in the column leaves.
    # Invert on the way in and apply on the way out, so callers only ever hand over
    # and receive pipelines holding genuine column densities -- and a warm start
    # from a previous FitResult round-trips exactly instead of being reinterpreted.
    from .constraints import invert_reparameterizations as _invert_reparams
    pipeline = _invert_reparams(constraints or (), pipeline)

    trainable, static = eqx.partition(pipeline, filter_fn)
    free_param_paths = _extract_paths(trainable)
    n_params = int(sum(np.size(L) for L in jax.tree_util.tree_leaves(trainable)))

    # Soft constraints ride as extra residual rows — the same mechanism the
    # VarPro branch uses for the continuum-coefficient prior. Nothing downstream
    # assumes len(residual) == n_pixels: _cost is 0.5*sum(r**2) and the Jacobian
    # is the residual's, both length-agnostic.
    from .constraints import apply_reparameterizations, binding_threshold
    _cons = tuple(constraints or ())
    # One residual block per dataset (a single pipeline is the one-dataset case):
    # pixels, then -- under VarPro -- that dataset's continuum-prior rows; the
    # constraint rows come once, at the end. See _fit_datasets / _dataset_rows.
    _ds = _fit_datasets(pipeline, spectra, windows_list, _weights_for,
                        marginalize_continuum, continuum_prior)
    # Penalty rows below this magnitude are invisible to LM's ftol test, so a
    # `relative` strength is quoted as a multiple of it and self-calibrates per
    # dataset instead of needing a hand-tuned constant.
    _r_min = binding_threshold(sum(int(np.count_nonzero(d["w_np"])) for d in _ds), ftol)

    # Jacobian of the residual inside the LM loop (see _LM_JACOBIAN). The custom_jvp
    # forms need at least one free parameter; with none, the reference path runs.
    jac_mode = _LM_JACOBIAN if n_params > 0 else "linearize"
    if jac_mode == "auto":
        # The chain rule through tau needs tau = sum_i tau_i(own params, offsets):
        # a reparameterization (ColumnRank) mixes columns ACROSS absorbers, and a
        # dataset without a restricted plan has no tau entry point.
        jac_mode = ("blocksparse"
                    if (all(d["plan"] is not None for d in _ds)
                        and not any(hasattr(c, "apply") for c in _cons))
                    else "dense")
    if jac_mode not in ("blocksparse", "dense", "linearize"):
        raise ValueError(f"unknown LM Jacobian mode {jac_mode!r}")
    _log.debug("least_squares_fit: %d params, Jacobian %s, restricted plans %s",
               n_params, jac_mode, [d["plan"] is not None for d in _ds])

    if solver is None:
        # Default norm: rms_norm averages scaled per-element residuals instead of
        # taking the max, so a single flat / unconstrained parameter direction
        # doesn't single-handedly block convergence the way optimistix's default
        # max_norm does.
        #
        # NOTE (behaviour, deliberately unchanged): the non-VarPro residual keeps one
        # row per spectrum pixel -- zero outside the likelihood mask -- and rms_norm
        # averages the Cauchy test over ALL of them, so that test is diluted by
        # sqrt(n_rows / n_masked) relative to a mask-only residual (2-8x on real
        # multi-ion systems). Dropping the zero rows would change when LM stops.
        chosen_norm = norm if norm is not None else optx.rms_norm
        solver_ = optx.LevenbergMarquardt(rtol=rtol, atol=atol, norm=chosen_norm)
    else:
        solver_ = solver

    # The compiled LM (_LMProgram) is cached: a later call with the same structure --
    # and, under _LM_BAKE, the same data, non-trainable arrays and settings -- reuses
    # its trace and executable instead of re-tracing the Jacobian rule and recompiling
    # the loop. The initial parameters are always an argument.
    static_arrays, static_rest = eqx.partition(static, _is_jax_array)
    data = tuple(d["data"] for d in _ds)
    args = (static_arrays, data)
    settings = (max_steps, ftol, gtol)
    prog = _lm_program(jac_mode=jac_mode, solver=solver_, joint=joint, datasets=_ds,
                       constraints=_cons, r_min=_r_min, static_rest=static_rest,
                       trainable=trainable, args=args, settings=settings)
    (final_y, final_loss_jax, total_steps_jax, reason_jax), at_optimum = prog.run(
        trainable, args, settings)

    reason_code = int(reason_jax)
    total_steps = int(total_steps_jax)
    final_loss = float(final_loss_jax)

    if reason_code == _R_CAUCHY:
        reason = _REASON_CAUCHY
    elif reason_code == _R_FTOL:
        reason = _REASON_FTOL
    elif reason_code == _R_GTOL:
        reason = _REASON_GTOL
    else:
        reason = _REASON_MAX_STEPS

    fitted_trainable = final_y
    fitted_pipeline = apply_reparameterizations(
        _cons, eqx.combine(fitted_trainable, static))
    converged = reason != _REASON_MAX_STEPS

    # Jacobian, residual and VarPro aux at the optimum.
    flat_np = _flatten_trainable_np(fitted_trainable)

    if at_optimum is not None and total_steps > 0:
        jac, resid_final, vp_aux = at_optimum
    elif jac_mode == "linearize":
        # The reference path: eager re-evaluation after the loop.
        def residuals_from_flat(flat: jax.Array) -> jax.Array:
            return prog.rc_fn(_unflatten_trainable(flat, fitted_trainable), args)[0]

        jac = (jax.jacfwd(residuals_from_flat)(jnp.asarray(flat_np))
               if flat_np.size > 0 else None)
        resid_final, vp_aux = prog.rc_fn(fitted_trainable, args)
    else:
        # A solver without a Gauss-Newton state (or max_steps=0): one call of the
        # jitted (output, J) the JVP rule uses.
        (resid_final, vp_aux), (jac, _) = prog.out_and_jac(flat_np, args)

    if flat_np.size > 0:
        jac_np = np.asarray(jac)
        # Covariance: pinv(J^T J) + small ridge.
        JtJ = jac_np.T @ jac_np
        ridge = 1e-12 * np.eye(JtJ.shape[0])
        try:
            cov_raw = np.linalg.pinv(JtJ + ridge)
        except np.linalg.LinAlgError:
            cov_raw = np.full_like(JtJ, np.nan)
        if any(hasattr(c, "apply") for c in _cons):
            # The optimizer worked in SEED coordinates but `fitted_pipeline` holds
            # real columns, so cov_raw must be pushed forward or every sigma on a
            # ranked column would be quoted in the wrong coordinates. One
            # jacfwd of the reparameterization at the optimum does it
            # (_LMProgram.reparam_jac); downstream (physical_summary, io) then needs
            # no knowledge of any of this.
            G = np.asarray(prog.reparam_jac(flat_np, args))
            cov_raw = G @ cov_raw @ G.T
    else:
        jac_np = np.zeros((0, 0))
        cov_raw = np.zeros((0, 0))

    resid_final = np.asarray(resid_final)

    marg_hat = None
    marg_cov = None
    marg_names: tuple = ()
    if marginalize_continuum:
        # Conditional continuum solution + covariance at the optimum, and write the
        # (clipped) ĉ back into the returned pipeline so plotting/forward calls see
        # the fitted continuum.
        fitted_pipeline, marg_hat, marg_cov, marg_names = _varpro_writeback(
            fitted_pipeline, _ds, vp_aux, joint)

    return FitResult(
        pipeline=fitted_pipeline,
        jacobian=jac_np,
        residuals=resid_final,
        n_steps=int(total_steps),
        converged=bool(converged),
        cov_raw=cov_raw,
        free_param_paths=free_param_paths,
        termination_reason=reason,
        final_loss=float(final_loss),
        marginalized_continuum=bool(marginalize_continuum),
        continuum_coef_hat=marg_hat,
        continuum_coef_cov=marg_cov,
        continuum_coef_names=marg_names,
    )


# ----------------------------------------------------------------------------
# Per-dataset residual blocks (a single pipeline is the one-dataset case; a
# JointPipeline has one per dataset, evaluated on its view), VarPro per dataset
# ----------------------------------------------------------------------------

# The per-dataset entries a compiled LM program closes over: geometry and flags, fixed
# by its cache key (_dataset_token). Everything numeric that is not geometry rides in
# d["data"]: compiled in by content under _LM_BAKE, else a program argument.
_STATIC_DATASET_KEYS = ("k", "varpro", "chunked", "n_wave", "sel", "plan", "chunk_idx")


def _fit_datasets(pipeline, spectra, windows_list, weights_for,
                  marginalize_continuum, continuum_prior) -> list[dict]:
    """Per-dataset inputs of the LM residual (see tahr.joint): the static geometry
    (``_STATIC_DATASET_KEYS``) and ``data``, the arrays the compiled LM compiles in
    (``_LM_BAKE``) or takes as arguments.

    The VarPro marginal is block-diagonal across datasets (each dataset's continuum
    coefficients touch only its own pixels), so solving it per dataset is exact.

    ``plan`` is the dataset's :class:`tahr.restricted.RestrictedPlan` (the model at
    the likelihood pixels only, exact), or None where it declines the geometry --
    then the full-grid path below is used, and ``data`` carries the full-grid arrays
    that path reads."""
    from .linear_marginal import ContinuumPrior, continuum_prior_arrays
    from .lsf import InstrumentLSF
    from .restricted import build_restricted_plan

    if is_joint(pipeline):
        lsfs, continua = pipeline.lsfs, pipeline.continua
        piece_offs = pipeline.piece_offsets()
    else:
        lsfs, continua, piece_offs = (pipeline.lsf,), (pipeline.continuum,), (0,)
    out = []
    for k, (sp, wins) in enumerate(zip(spectra, windows_list)):
        lsf, cont = lsfs[k], continua[k]
        w_np = weights_for(sp, wins)
        sel = np.flatnonzero(w_np > 0)
        n_wave = int(len(sp.wave_aa))
        varpro = bool(marginalize_continuum and cont is not None)
        plan = build_restricted_plan(lsf, sp.wave_aa, sel, cont if varpro else None)
        w_S = w_np[sel]
        d = {"k": k, "w_np": w_np, "chunked": isinstance(lsf, InstrumentLSF),
             "varpro": varpro, "n_wave": n_wave, "sel_np": sel, "sel": jnp.asarray(sel),
             "plan": plan}
        data = {"w_S": w_S, "flux_S": np.asarray(sp.flux, np.float64)[sel]}
        if not varpro and plan is None:
            data.update(w=w_np, flux=sp.flux, wave=sp.wave_aa)
        if varpro:
            mu, sig, names = continuum_prior_arrays(
                cont, continuum_prior or ContinuumPrior(), piece_offset=piece_offs[k])
            d["names"] = names
            data.update(mu=mu, sig=sig, inv_var_S=w_S * w_S)
            if plan is None:
                d["chunk_idx"] = (jnp.asarray(lsf.chunk_indices_flat) if d["chunked"]
                                  else None)
                data.update(wave=sp.wave_aa,
                            lsf_base=lsf(jnp.zeros(n_wave, dtype=jnp.float64)))
        # device_put only -- no eager XLA op, nothing to compile
        d["data"] = {name: jnp.asarray(v) for name, v in data.items()}
        out.append(d)
    return out


def _dataset_rows(d, dd, view, tau=None):
    """``(row blocks, aux)`` of one dataset -- static entries ``d``, arrays ``dd`` (its
    ``data``): weighted pixels (+ its VarPro prior rows), and ``(ĉ, chol L)`` under
    VarPro (else None).

    The non-VarPro block keeps one row per spectrum pixel (zero off the mask) on the
    restricted path too: optimistix's rms-norm Cauchy test averages over every row,
    so dropping the zeros would change when LM terminates."""
    plan = d["plan"]
    if d["varpro"]:
        from .linear_marginal import marginal_loglike, model_affine_parts
        if plan is not None:
            m0_S, M_S = plan.affine_parts_from_tau(view, plan.tau(view) if tau is None
                                                   else tau)
        else:
            m0_full, M_rows = model_affine_parts(view, dd["wave"], chunk_idx=d["chunk_idx"],
                                                 lsf_base=dd["lsf_base"])
            m0_S = m0_full[d["sel"]]
            M_S = M_rows[:, d["sel"]].T
        _, chat, chol_L = marginal_loglike(dd["flux_S"] - m0_S, M_S, dd["inv_var_S"],
                                           dd["mu"], dd["sig"])
        return ([dd["w_S"] * (m0_S + M_S @ chat - dd["flux_S"]),
                 (chat - dd["mu"]) / dd["sig"]],
                (chat, chol_L))
    if plan is not None:
        model_S = plan.model_at_sel_from_tau(view, plan.tau(view) if tau is None else tau)
        r_S = dd["w_S"] * (model_S - dd["flux_S"])
        return [jnp.zeros(d["n_wave"], r_S.dtype).at[d["sel"]].set(r_S)], None
    model_flux = view._call_chunked(dd["wave"]) if d["chunked"] else view(dd["wave"])
    return [dd["w"] * (model_flux - dd["flux"])], None


@jax.jit
def _bounded_inv_jit(y, lo, hi):
    """:func:`bounded_inv` with per-element bounds, as ONE compiled call (cached per
    length) -- not a handful of eager ops per continuum piece. Bit-identical to the
    eager per-piece evaluation (tested): the same elementwise ops on the same IEEE
    doubles, and no multiply-add for XLA to contract into an FMA under jit. (That
    contraction is why moving eager arithmetic into a jit is NOT exact in general --
    ``a + b*c`` differs in ~1/4 of elements -- and why ColumnRank's eager invert /
    apply stay eager. NumPy is no substitute either: its log differs from XLA's by an
    ulp in ~0.1% of inputs.)"""
    return bounded_inv(y, lo, hi)


def _clipped_coef_pieces(pieces, vals):
    """Write knot values into pieces, clipped into each piece's coef_bounds."""
    nks = [len(piece.knot_coef_raw) for piece in pieces]
    bounds = [(float(piece.coef_bounds[0]), float(piece.coef_bounds[1])) for piece in pieces]
    lo = np.concatenate([np.full(nk, b[0]) for nk, b in zip(nks, bounds)] + [np.zeros(0)])
    hi = np.concatenate([np.full(nk, b[1]) for nk, b in zip(nks, bounds)] + [np.zeros(0)])
    v = np.asarray(vals, np.float64)[:lo.size]
    clipped_any = bool(np.any(v < lo) or np.any(v > hi))
    new_raw = np.asarray(_bounded_inv_jit(np.clip(v, lo, hi), lo, hi))
    new_pieces, idx0 = [], 0
    for piece, nk in zip(pieces, nks):
        new_pieces.append(eqx.tree_at(lambda p: p.knot_coef_raw, piece,
                                      jnp.asarray(new_raw[idx0:idx0 + nk])))
        idx0 += nk
    return tuple(new_pieces), clipped_any


def _varpro_writeback(fitted, datasets, vp_aux, joint):
    """Write each marginalized dataset's conditional continuum ĉ (from ``vp_aux``, the
    residual's aux at the optimum) into the pipeline, clipped into coef_bounds;
    return the GLOBAL (concatenated, block-diagonal) hat/cov/names."""
    hats, covs, names = [], [], []
    clipped = False
    for d, (chat, chol_L) in zip([d for d in datasets if d["varpro"]], vp_aux):
        k = d["k"]
        # Concrete arrays already: NumPy/SciPy here, not eager JAX ops that each
        # compile an XLA executable for a one-off n_c x n_c product.
        L_np = np.asarray(chol_L)
        Linv = scipy.linalg.solve_triangular(L_np, np.eye(L_np.shape[0]), lower=True)
        hat_k = np.asarray(chat)
        hats.append(hat_k)
        covs.append(Linv.T @ Linv)
        names += list(d["names"])
        pieces = fitted.continua[k].pieces if joint else fitted.continuum.pieces
        new_pieces, c = _clipped_coef_pieces(pieces, hat_k)
        clipped |= c
        if joint:
            fitted = eqx.tree_at(lambda p, k=k: p.continua[k].pieces, fitted, new_pieces)
        else:
            fitted = eqx.tree_at(lambda p: p.continuum.pieces, fitted, new_pieces)
    if clipped:
        _log.warning("VarPro: conditional continuum ĉ falls outside coef_bounds for some "
                     "knots; the returned pipeline stores clipped values "
                     "(FitResult.continuum_coef_hat keeps the unclipped solution).")
    n_tot = sum(c.shape[0] for c in covs)
    cov = np.zeros((n_tot, n_tot))
    i0 = 0
    for c in covs:
        cov[i0:i0 + c.shape[0], i0:i0 + c.shape[0]] = c
        i0 += c.shape[0]
    return fitted, np.concatenate(hats) if hats else np.zeros(0), cov, tuple(names)


# ----------------------------------------------------------------------------
# The compiled LM, cached on the static structure of a fit
# ----------------------------------------------------------------------------

# Reason codes inside the loop (numeric under jit); least_squares_fit maps them to
# the _REASON_* strings.
_R_CONTINUING = 0
_R_CAUCHY = 1
_R_FTOL = 2
_R_GTOL = 3

# Most recently used programs, by structure key. Each holds its jitted functions, so
# JAX's own trace and executable caches (keyed on those functions) live as long as
# the entry does.
_PROGRAMS: OrderedDict = OrderedDict()
_PROGRAM_CACHE_SIZE = 8


def _is_jax_array(x) -> bool:
    return isinstance(x, jax.Array)


class _Uncacheable(Exception):
    """A static value with no content-based hash: the fit builds a fresh program."""


def _token(x):
    """Hashable, content-based token of a STATIC value: one that a compiled program
    bakes in as a constant (NumPy arrays by content)."""
    if x is None or isinstance(x, (bool, int, float, complex, str, bytes)):
        return (type(x).__name__, x)
    if isinstance(x, (np.ndarray, np.generic, jax.Array)):
        a = np.ascontiguousarray(np.asarray(x))
        return ("array", a.dtype.str, a.shape, hashlib.sha1(a.tobytes()).hexdigest())
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, tuple(_token(v) for v in x))
    if isinstance(x, dict):
        return ("dict", tuple((k, _token(x[k])) for k in sorted(x)))
    try:
        hash(x)
    except TypeError:
        raise _Uncacheable(type(x).__name__) from None
    return ("object", x)


def _tree_token(tree):
    """Structure + leaf VALUES of a static pytree (its treedef carries the
    ``eqx.field(static=True)`` values)."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return (treedef, tuple(_token(L) for L in leaves))


def _aval_token(tree):
    """Structure + leaf shapes / dtypes of a pytree that is passed as an ARGUMENT
    (its values are not part of the program)."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return (treedef, tuple((tuple(np.shape(L)), np.dtype(L.dtype).str
                            if hasattr(L, "dtype") else type(L).__name__,
                            bool(getattr(L, "weak_type", False))) for L in leaves))


def _dataset_token(d):
    plan = d["plan"]
    return (d["k"], d["varpro"], d["chunked"], d["n_wave"], _token(d["sel_np"]),
            None if plan is None else plan.fingerprint(), "chunk_idx" in d)


def _lm_program(*, jac_mode, solver, joint, datasets, constraints, r_min,
                static_rest, trainable, args, settings):
    """The :class:`_LMProgram` for this fit: from the cache when an earlier call had
    the same key, else built (and cached when the key is hashable).

    The key is everything a program bakes in: the Jacobian mode, the pipeline's
    static half (treedef with its static fields, non-array leaves by value), the
    shapes of the initial parameters, each dataset's geometry (pixel selection,
    restricted plan), the constraints, the solver and the constraint-row threshold;
    and ``args = (static_arrays, data)`` with ``settings = (max_steps, ftol, gtol)``
    by content under :data:`_LM_BAKE` (else by shape: they are arguments)."""
    bake = bool(_LM_BAKE)
    try:
        values = ((_tree_token(args), _token(settings)) if bake
                  else (_aval_token(args),))
        key = (bake, jac_mode, joint, _tree_token(static_rest), _aval_token(trainable),
               values, tuple(_dataset_token(d) for d in datasets), _token(constraints),
               r_min if constraints else None, _tree_token(solver))
        hash(key)
    except (_Uncacheable, TypeError):
        key = None
    if key is not None:
        prog = _PROGRAMS.get(key)
        if prog is not None:
            _PROGRAMS.move_to_end(key)
            return prog
    prog = _LMProgram(jac_mode=jac_mode, solver=solver, joint=joint, datasets=datasets,
                      constraints=constraints, r_min=r_min, static_rest=static_rest,
                      template=trainable, bake=(args, settings) if bake else None)
    if key is not None:
        _PROGRAMS[key] = prog
        while len(_PROGRAMS) > _PROGRAM_CACHE_SIZE:
            _PROGRAMS.popitem(last=False)
    return prog


class _LMProgram:
    """The jitted pieces of one LM fit (see :func:`_lm_program`).

    Closes over geometry -- the restricted plans' index arrays and kernels, the
    pipeline's static half, the constraints, the solver -- and, when ``bake`` is
    given (:data:`_LM_BAKE`), over ``bake = (args, settings)`` too: the values the
    uncached code compiled in as constants. ``y0`` (the trainable pytree) is always an
    argument. ``args = (static_arrays, data)`` holds the pipeline's other jax arrays and,
    per dataset, the weights, flux and continuum prior; ``settings = (max_steps, ftol,
    gtol)``. Every method takes them, and ignores them when baked:

    * ``run(y0, args, settings)`` -- the whole LM: solver init, the while loop, and
      J / residual / aux read from the final state;
    * ``out_and_jac(x, args)`` -- the JVP rule's ``((residual, aux), J)`` at a flat x;
    * ``rc_fn(t, args)`` -- the residual itself (the reference path evaluates it
      eagerly after the loop, with ``args`` as given);
    * ``reparam_jac(x, args)`` -- d(reparameterized trainable)/dx, for the ColumnRank
      covariance push-forward.
    """

    def __init__(self, *, jac_mode, solver, joint, datasets, constraints, r_min,
                 static_rest, template, bake=None):
        from optimistix._misc import NoneAux

        from .constraints import apply_reparameterizations, constraint_rows

        ds = [{k: d[k] for k in _STATIC_DATASET_KEYS if k in d} for d in datasets]
        cons = tuple(constraints)

        def model_of(t, static_arrays):
            return eqx.combine(t, static_arrays, static_rest)

        def rows(model, data, taus=None):
            """(weighted residual, aux) of a built model; aux holds the VarPro (ĉ,
            chol L) of every marginalized dataset, in dataset order. ``taus`` (one
            optical-depth vector per dataset, at its plan's eval pixels) is the
            block-sparse Jacobian's entry point; None evaluates tau here."""
            parts, aux = [], []
            for i, (d, dd) in enumerate(zip(ds, data)):
                view = model.view(d["k"]) if joint else model
                r, a = _dataset_rows(d, dd, view, None if taus is None else taus[i])
                parts += r
                if a is not None:
                    aux.append(a)
            if cons:
                parts.append(constraint_rows(cons, model, r_min))
            return jnp.concatenate(parts), tuple(aux)

        def rc_fn(t, args):
            return rows(apply_reparameterizations(cons, model_of(t, args[0])), args[1])

        make_wrapped = out_and_jac = None
        if jac_mode == "blocksparse":
            def _tau_fn(i):
                def tau_i(t, args):
                    model = model_of(t, args[0])
                    out = []
                    for d in ds:
                        view = model.view(d["k"]) if joint else model
                        out.append(view.absorbers[i].tau(d["plan"].wave_tau(view)))
                    return tuple(out)
                return tau_i

            make_wrapped, out_and_jac = _blocksparse_jacobian(
                lambda taus, t, args: rows(model_of(t, args[0]), args[1], taus),
                [_tau_fn(i) for i in range(len(template.absorbers))],
                _absorber_index_sets(template), template)
        elif jac_mode == "dense":
            make_wrapped, out_and_jac = _dense_jacobian(rc_fn, template)

        # Every Gauss-Newton-family solver keeps f_info (residual + Jacobian operator)
        # and aux at its last ACCEPTED iterate -- which is exactly the y it returns.
        read_state = (jac_mode != "linearize"
                      and isinstance(solver, optx.AbstractGaussNewton))
        options: dict = {"jac": "fwd"}
        tags: frozenset = frozenset()

        def _cost(state):
            return 0.5 * jnp.sum(state.f_info.residual ** 2)

        def _grad_max(state):
            grad = state.f_info.compute_grad()
            # Skip zero-size leaves: a component can legitimately contribute no free
            # parameters (e.g. a continuum piece with n_interior_knots=0 has an empty
            # knot_loc_raw), and jnp.max over an empty array has no identity.
            leaves = [L for L in jax.tree_util.tree_leaves(grad) if np.size(L) > 0]
            if not leaves:
                return jnp.array(0.0)
            return jnp.max(jnp.stack([jnp.max(jnp.abs(L)) for L in leaves]))

        def run(y0, args, max_steps, ftol, gtol):
            # Manual LM loop using optimistix's solver primitives directly, so LM
            # trust-region / damping state persists across iterations (a chunked
            # restart-each-chunk approach loses this and stalls). The loop adds two
            # extra termination criteria (ftol, gtol) on top of optimistix's cauchy.
            if jac_mode == "linearize":
                # Optimistix's solver.step expects fn to return (out, aux).
                lm_fn = NoneAux(lambda t, _aux: rc_fn(t, args)[0])
                f_struct, aux_struct = jax.eval_shape(lambda: lm_fn(y0, None))
            else:
                # The aux (VarPro ĉ, chol L) rides optimistix's has_aux channel, so the
                # final solver state holds it at the optimum alongside the residual
                # and J.
                wrapped = make_wrapped(args)

                def lm_fn(t, _args):
                    return wrapped(t)

                # Shapes from the jitted (output, J) the JVP rule calls: this traces it
                # once, and optimistix's init and the loop body then reuse that trace.
                (f_struct, aux_struct), _ = jax.eval_shape(out_and_jac,
                                                           _flatten_trainable(y0), args)
            init_state = solver.init(lm_fn, y0, None, options, f_struct, aux_struct, tags)

            # Optimistix's solver state contains a FunctionLinearOperator wrapping a
            # jaxpr (non-traceable). Split into dynamic (arrays) and static halves; only
            # the dynamic half is carried through ``lax.while_loop``. Recombine inside
            # the body to call ``solver.step``. This mirrors what optimistix's own
            # ``_iterate`` does internally.
            dynamic_init_state, static_state = eqx.partition(init_state, eqx.is_array)
            init_carry = (
                y0,                           # y
                dynamic_init_state,           # solver state (arrays only)
                jnp.array(jnp.inf),           # prev_loss (only updates on accepted steps)
                jnp.array(0, dtype=jnp.int32),  # prev_num_accepted (for change detection)
                jnp.array(0, dtype=jnp.int32),  # num_steps (LM iterations, incl. rejected)
                jnp.array(_R_CONTINUING, dtype=jnp.int32),
            )

            def cond_fn(carry):
                _, _, _, _, num_steps, reason_code = carry
                return (reason_code == _R_CONTINUING) & (num_steps < max_steps)

            def body_fn(carry):
                y, dynamic_state, prev_loss, prev_accepted, num_steps, _ = carry
                state = eqx.combine(static_state, dynamic_state)
                new_y, new_state, _aux = solver.step(lm_fn, y, None, options, state, tags)
                new_steps = num_steps + 1

                # Did this LM iteration actually accept its proposed step? When the
                # trust region rejects the step, ``state.f_info`` is held over from
                # the previous iteration — so loss and gradient haven't changed and
                # ftol/gtol must NOT be evaluated against the stale comparison.
                step_accepted = new_state.num_accepted_steps > prev_accepted

                cauchy_fired = new_state.terminate

                # ftol: relative loss change vs. previous accepted step.
                cur_loss = _cost(new_state)
                ftol_threshold = ftol * jnp.maximum(jnp.abs(prev_loss), 1.0)
                ftol_fired = (
                    step_accepted
                    & jnp.isfinite(prev_loss)
                    & (jnp.abs(cur_loss - prev_loss) < ftol_threshold)
                )

                # gtol: max-norm gradient (J^T r). Only meaningful on accepted steps.
                gtol_fired = step_accepted & (_grad_max(new_state) < gtol)

                new_reason = jnp.where(
                    cauchy_fired, _R_CAUCHY,
                    jnp.where(ftol_fired, _R_FTOL,
                    jnp.where(gtol_fired, _R_GTOL, _R_CONTINUING)),
                ).astype(jnp.int32)

                # prev_loss tracks the last accepted-step loss.
                new_prev_loss = jnp.where(step_accepted, cur_loss, prev_loss)
                new_dynamic_state, _new_static_state = eqx.partition(new_state,
                                                                     eqx.is_array)
                return (
                    new_y,
                    new_dynamic_state,
                    new_prev_loss,
                    new_state.num_accepted_steps.astype(jnp.int32),
                    new_steps,
                    new_reason,
                )

            y, dyn, loss, _acc, steps, reason = jax.lax.while_loop(cond_fn, body_fn,
                                                                   init_carry)
            at_optimum = None
            if read_state:
                # J / residual / aux at the returned y, straight from the final state:
                # no post-fit evaluation (and no post-fit compile) at all. J @ I of the
                # dense-Jacobian operator is J itself.
                fstate = eqx.combine(static_state, dyn)
                at_optimum = (fstate.f_info.jac.as_matrix(), fstate.f_info.residual,
                              fstate.aux)
            return (y, loss, steps, reason), at_optimum

        mask = jax.tree_util.tree_map(lambda x: x is not None, template,
                                      is_leaf=lambda x: x is None)

        def applied_flat(flat, static_arrays):
            # Flatten with the SAME mask that defined the trainable vector. Filtering
            # by eqx.is_inexact_array instead also flattened the leaves held OUT of the
            # LM -- the VarPro-solved continuum coefficients, frozen absorber leaves --
            # so G gained extra rows, cov_raw grew past the parameter count, and every
            # parameter flattened AFTER the first such leaf (continuum knot locations,
            # wave offsets) read its sigma from the wrong row: measured sigma = 0 for a
            # wave offset under VarPro + ColumnRank. Absorbers, flattened first, were
            # unaffected, which is why ranked fits looked fine.
            t = _unflatten_trainable(flat, template)
            return _flatten_trainable(eqx.filter(
                apply_reparameterizations(cons, model_of(t, static_arrays)), mask))

        self.jac_mode = jac_mode
        self.rc_fn = rc_fn
        if bake is None:
            run_jit = jax.jit(run)
            g_jit = jax.jit(jax.jacfwd(applied_flat))

            def run_(y0, args, settings):
                max_steps, ftol, gtol = settings
                return run_jit(y0, args, np.int32(max_steps), np.float64(ftol),
                               np.float64(gtol))

            def oaj_(x, args):
                return out_and_jac(x, args)

            def reparam_(flat, args):
                return g_jit(flat, args[0])
        else:
            # Concrete values closed over by a jit are compile-time constants, as the
            # uncached code's closures were.
            b_args, b_settings = bake
            run_jit = jax.jit(lambda y0: run(y0, b_args, *b_settings))
            oaj_jit = (None if out_and_jac is None
                       else jax.jit(lambda x: out_and_jac(x, b_args)))
            g_jit = jax.jit(lambda flat: jax.jacfwd(applied_flat)(flat, b_args[0]))

            def run_(y0, args, settings):
                return run_jit(y0)

            def oaj_(x, args):
                return oaj_jit(x)

            def reparam_(flat, args):
                return g_jit(flat)

        self.run = run_
        self.out_and_jac = oaj_
        self.reparam_jac = reparam_
        self._run_jit = run_jit


# ----------------------------------------------------------------------------
# Jacobians of the LM residual
# ----------------------------------------------------------------------------


def _with_dense_jvp(primal, out_and_jac):
    """``primal(t) -> (residual, aux)`` wrapped in a ``custom_jvp`` whose JVP is
    ``J @ dt``, with ``(output, J)`` from ``out_and_jac(flat_params)``.

    ``out_and_jac`` calls a jitted function: optimistix traces the JVP rule twice (its
    ``init`` and the loop body), and :class:`_LMProgram` takes the residual's shape
    from it as well, so the expensive trace -- the model's JVP along every parameter
    -- happens once and is reused from JAX's trace cache."""
    f = jax.custom_jvp(primal)

    @f.defjvp
    def _f_jvp(primals, tangents):
        (t,), (dt,) = primals, tangents
        out, J = out_and_jac(_flatten_trainable(t))
        d = _flatten_trainable(dt)
        return out, jax.tree_util.tree_map(lambda Jl: Jl @ d, J)

    return f


def _dense_jacobian(rc_fn, template):
    """``rc_fn(t, args) -> (residual, aux)`` wrapped in a ``custom_jvp`` whose JVP is
    ``J @ dt``, with the dense Jacobian ``J`` formed in the PRIMAL pass (a vmap of
    jvp over the parameter basis -- exactly what ``jax.jacfwd`` does). Returns
    ``(make_wrapped, out_and_jac)``: ``out_and_jac(x, args)`` is jitted, and
    ``make_wrapped(args)`` is the residual of ``t`` at those arguments; see
    :func:`_with_dense_jvp`.

    Optimistix linearizes the residual every LM iteration and keeps the
    linearization's saved residuals -- every chunk pixel's Voigt and LSF
    intermediates -- in the solver state that the while loop carries (twice: the
    f_info and the descent state). On large multi-window fits that state alone
    reached 6-34 GB. Under this rule the only thing ``jax.linearize`` saves
    is ``J`` (n_rows x n_params); the operator the QR step materializes is a matmul
    with it; and the final state hands back J, the residual and the aux (VarPro ĉ,
    chol L) at the optimum, with no post-fit evaluation. Same derivatives, same LM
    algorithm: equal to rounding."""
    def rc_flat(flat, args):
        return rc_fn(_unflatten_trainable(flat, template), args)

    @jax.jit
    def out_and_jac(x, args):
        basis = jnp.eye(x.shape[0], dtype=x.dtype)
        return jax.vmap(lambda v: jax.jvp(lambda xx: rc_flat(xx, args), (x,), (v,)),
                        out_axes=(None, -1))(basis)

    def make_wrapped(args):
        return _with_dense_jvp(lambda t: rc_fn(t, args), lambda x: out_and_jac(x, args))

    return make_wrapped, out_and_jac


def _absorber_index_sets(template) -> list[np.ndarray]:
    """Flat-vector indices each absorber's optical depth depends on: its own
    trainable leaves, plus every wave offset's (an offset shifts the wavelengths
    all absorbers see). Same flat order as :func:`_flatten_trainable`."""
    leaves, treedef = jax.tree_util.tree_flatten(template)
    idx_leaves, off = [], 0
    for leaf in leaves:
        size = int(np.prod(leaf.shape))
        idx_leaves.append(np.arange(off, off + size).reshape(leaf.shape))
        off += size
    idx_tree = jax.tree_util.tree_unflatten(treedef, idx_leaves)

    def _cat(tree):
        ls = [np.ravel(L) for L in jax.tree_util.tree_leaves(tree)]
        return np.concatenate(ls) if ls else np.zeros(0, np.int64)

    offsets = _cat(idx_tree.wave_offsets)
    return [np.concatenate([_cat(a), offsets]) for a in idx_tree.absorbers]


def _blocksparse_jacobian(g_fn, tau_fns, index_sets, template):
    """As :func:`_dense_jacobian`, for a residual ``g(tau(t), t, args)`` whose optical
    depth is a sum over absorbers, ``tau = sum_i tau_i(t, args)`` (a tuple: one vector
    per dataset). By the chain rule

        J = dg/dtau . sum_i dtau_i/dtheta  +  dg/dtheta |_tau

    and ``dtau_i/dtheta`` is nonzero only on ``index_sets[i]`` (the absorber's own
    parameters and the wave offsets). So each absorber's Voigt -- the expensive part
    -- is pushed forward along its own few parameters instead of along all n_params
    basis tangents as ``jax.jacfwd`` does, and only the post-Voigt map g (exp,
    continuum, LSF, VarPro solve, constraint rows) is pushed along all n_params
    columns. Exact: the same derivatives, summed in a different order. Returns
    ``(make_wrapped, out_and_jac)``; see :func:`_dense_jacobian`."""
    def unflat(flat):
        return _unflatten_trainable(flat, template)

    def _sum(parts):
        acc = parts[0]
        for p in parts[1:]:
            acc = tuple(a + b for a, b in zip(acc, p))
        return acc

    @jax.jit
    def out_and_jac(x, args):
        t = unflat(x)
        n = x.shape[0]
        eye = jnp.eye(n, dtype=x.dtype)
        taus, T = [], None
        for tf, idx in zip(tau_fns, index_sets):
            if idx.size == 0:
                taus.append(tf(t, args))
                continue
            ti, Ti = jax.vmap(
                lambda v, tf=tf: jax.jvp(lambda ff: tf(unflat(ff), args), (x,), (v,)),
                out_axes=(None, -1))(eye[idx])
            taus.append(ti)
            if T is None:
                T = tuple(jnp.zeros((a.shape[0], n), x.dtype) for a in ti)
            T = tuple(Tk.at[:, idx].add(Tik) for Tk, Tik in zip(T, Ti))
        tau = _sum(taus)
        if T is None:
            T = tuple(jnp.zeros((a.shape[0], n), x.dtype) for a in tau)
        return jax.vmap(
            lambda vx, vt: jax.jvp(lambda ta, xx: g_fn(ta, unflat(xx), args), (tau, x),
                                   (vt, vx)),
            in_axes=(0, -1), out_axes=(None, -1))(eye, T)

    def make_wrapped(args):
        def primal(t):
            return g_fn(_sum([tf(t, args) for tf in tau_fns]), t, args)

        return _with_dense_jvp(primal, lambda x: out_and_jac(x, args))

    return make_wrapped, out_and_jac
# ----------------------------------------------------------------------------
# physical_summary: walk the pipeline and convert raw σ to physical σ
# ----------------------------------------------------------------------------


def _bijector_jacobian_for_param(uses_log: bool, raw: float, lo: float, hi: float) -> float:
    """Return the derivative of the parameter's bijector w.r.t. raw at this value.

    Uses ``log_bounded`` for N and T (``uses_log=True``); linear ``bounded`` otherwise.
    """
    if uses_log:
        def f(r):
            return log_bounded(r, lo, hi)
    else:
        def f(r):
            return bounded(r, lo, hi)

    return float(jax.grad(f)(jnp.asarray(raw)))


def physical_summary(fit_result: FitResult) -> dict[str, dict]:
    """Convert the raw-space covariance into a per-parameter physical-space summary.

    For each scalar fitted parameter on the pipeline (column density per ion,
    velocity offset, broadening pieces, continuum knots, wavelength offsets),
    keyed by its flat-order name (``"absorber_0_N_HI"``, ``"continuum_0_loc1"``,
    ``"continuum_0_coef2"``, ...), returns a dict::

        {"value": float (physical, linear: cm^-2 for N, not log10),
         "sigma": float (physical, from 1D Jacobian transform of σ_raw),
         "lo": float, "hi": float}

    ``lo``/``hi`` are the hard bounds. ``sigma`` is a linearization at the optimum
    (the raw covariance's diagonal pushed through each parameter's 1-D bijector
    Jacobian), so it is not a reliable interval for a parameter near a bound or
    along a non-linear degeneracy. Marginalized continuum
    coefficients (``marginalize_continuum=True``) are reported from their
    conditional solution ĉ and its covariance.
    """
    summary: dict[str, dict] = {}
    cov = fit_result.cov_raw
    # Free parameters in the same flat order as the covariance matrix (== the order
    # of _flatten_trainable). One ParamSpec per scalar parameter. Under VarPro the
    # continuum coefficients are NOT LM parameters — drop their specs so the spec
    # order realigns with the covariance columns (they're reported separately below
    # from the conditional solution).
    specs = walk_param_specs(fit_result.pipeline)
    if getattr(fit_result, "marginalized_continuum", False):
        specs = [s for s in specs if s.kind != "continuum_coef"]

    # Sanity: number of specs should match the flat-vector size.
    n_params = cov.shape[0] if cov.size > 0 else 0
    if n_params != len(specs):
        _log.warning(
            "physical_summary: parameter count mismatch (cov=%d, entries=%d). "
            "Returning best-effort summary.",
            n_params,
            len(specs),
        )

    n_safe = min(n_params, len(specs))
    _loc_jac_cache: dict[str, np.ndarray] = {}
    for idx in range(n_safe):
        spec = specs[idx]
        var_raw = max(float(cov[idx, idx]), 0.0)
        sigma_raw = float(np.sqrt(var_raw))
        if spec.logical_kind == "loc":
            # Location specs carry the PHYSICAL knot position (Å) with the piece
            # domain as bounds. σ maps the raw-leaf covariance through the
            # diagonal of the joint monotone-map Jacobian (per-knot 1-D
            # approximation — cross-knot terms dropped like everywhere else).
            physical_value = float(spec.raw)
            prefix = spec.name.rsplit("_loc", 1)[0]
            if prefix not in _loc_jac_cache:
                raw_vec = jnp.asarray(spec.select(fit_result.pipeline))
                from .bijectors import monotone_increasing
                J = jax.jacfwd(lambda r: monotone_increasing(r, spec.lo, spec.hi))(raw_vec)
                _loc_jac_cache[prefix] = np.abs(np.diag(np.asarray(J)))
            k = int(spec.name.rsplit("_loc", 1)[1])
            sigma_phys = float(_loc_jac_cache[prefix][k]) * sigma_raw
        else:
            jacobian = _bijector_jacobian_for_param(spec.uses_log, spec.raw, spec.lo, spec.hi)
            bij = log_bounded if spec.uses_log else bounded
            physical_value = float(bij(jnp.asarray(spec.raw), spec.lo, spec.hi))
            sigma_phys = abs(jacobian) * sigma_raw
        summary[spec.name] = {
            "value": physical_value,
            "sigma": sigma_phys,
            "lo": spec.lo,
            "hi": spec.hi,
        }

    # Marginalized continuum coefficients: report the conditional solution ĉ ± σ
    # (physical values directly — no bijector involved).
    if (getattr(fit_result, "marginalized_continuum", False)
            and fit_result.continuum_coef_hat is not None):
        hat = fit_result.continuum_coef_hat
        covc = fit_result.continuum_coef_cov
        bounds_list: list[tuple[float, float]] = []
        for piece in all_continuum_pieces(fit_result.pipeline):
            bounds_list += [(float(piece.coef_bounds[0]),
                             float(piece.coef_bounds[1]))] * len(piece.knot_coef_raw)
        for i, name in enumerate(fit_result.continuum_coef_names):
            lo_c, hi_c = bounds_list[i] if i < len(bounds_list) else (float("nan"), float("nan"))
            sig = (float(np.sqrt(max(float(covc[i, i]), 0.0)))
                   if covc is not None else float("nan"))
            summary[name] = {"value": float(hat[i]), "sigma": sig, "lo": lo_c, "hi": hi_c}
    return summary
