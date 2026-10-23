"""Levenberg-Marquardt least-squares fitting + covariance + physical-parameter summary.

The fit operates in the unconstrained (raw) parameter space — bijectors carry raw
values to physical space inside the model's forward pass. The :class:`FitResult`
covariance is computed in raw space; :func:`physical_summary` converts to physical
σ via the bijector Jacobian.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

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
    (used by VarPro: coefficients are solved linearly, not LM-optimized)."""
    seen: set[int] = set()
    selectors = []
    for spec in walk_param_specs(pipeline):
        if spec.kind != "continuum_coef":
            continue
        leaf_id = id(spec.select(pipeline))
        if leaf_id in seen:
            continue
        seen.add(leaf_id)
        selectors.append(spec.select)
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

    if not joint:
        weights_np = _weights_for(spectrum, windows)
        weights = jnp.asarray(weights_np)
        flux_jax = jnp.asarray(spectrum.flux)
        wave_jax = jnp.asarray(spectrum.wave_aa)

    # Reparameterizing constraints (ColumnRank) store SEEDS in the column leaves.
    # Invert on the way in and apply on the way out, so callers only ever hand over
    # and receive pipelines holding genuine column densities -- and a warm start
    # from a previous FitResult round-trips exactly instead of being reinterpreted.
    from .constraints import invert_reparameterizations as _invert_reparams
    pipeline = _invert_reparams(constraints or (), pipeline)

    trainable, static = eqx.partition(pipeline, filter_fn)
    free_param_paths = _extract_paths(trainable)

    # Use the chunked forward path when the LSF has chunk info — this evaluates
    # τ/continuum only at pixels inside an LSF chunk, skipping ~70% of the spectrum
    # for typical fit windows. The mask-weighted residuals are unchanged because the
    # skipped pixels have weight 0.
    from .lsf import InstrumentLSF
    use_chunked = (not joint) and isinstance(pipeline.lsf, InstrumentLSF)

    # Soft constraints ride as extra residual rows — the same mechanism the
    # VarPro branch below already uses for the continuum-coefficient prior.
    # Nothing downstream assumes len(residual) == n_pixels: _cost is
    # 0.5*sum(r**2) and the Jacobian is jacfwd of the residual, both
    # length-agnostic.
    from .constraints import (apply_reparameterizations, binding_threshold,
                              constraint_rows)
    _cons = tuple(constraints or ())
    # Penalty rows below this magnitude are invisible to LM's ftol test, so a
    # `relative` strength is quoted as a multiple of it and self-calibrates per
    # dataset instead of needing a hand-tuned constant.
    if joint:
        _ds = _joint_datasets(pipeline, spectra, windows_list, _weights_for,
                              marginalize_continuum, continuum_prior)
        _r_min = binding_threshold(sum(int(np.count_nonzero(d["w_np"])) for d in _ds), ftol)
    else:
        _r_min = binding_threshold(int(np.count_nonzero(weights_np)), ftol)

    if joint:
        def residuals_fn(t, _aux):
            model = apply_reparameterizations(_cons, eqx.combine(t, static))
            parts = []
            for d in _ds:
                parts += _joint_dataset_rows(d, model.view(d["k"]))
            if _cons:
                parts.append(constraint_rows(_cons, model, _r_min))
            return jnp.concatenate(parts)
    elif not marginalize_continuum:
        def residuals_fn(t, _aux):
            model = apply_reparameterizations(_cons, eqx.combine(t, static))
            if use_chunked:
                model_flux = model._call_chunked(wave_jax)
            else:
                model_flux = model(wave_jax)
            resid_px = weights * (model_flux - flux_jax)
            if not _cons:
                return resid_px
            return jnp.concatenate([resid_px, constraint_rows(_cons, model, _r_min)])
    else:
        # Variable projection: residual over MASKED pixels at the exactly-solved
        # conditional continuum ĉ(θ), plus the Gaussian-prior rows on ĉ. See
        # tahr.linear_marginal (this is the profile of the same posterior the
        # marginalized MCMC samples, minus its ½log|A(θ)| term — standard VarPro).
        from .linear_marginal import (
            ContinuumPrior, continuum_prior_arrays, marginal_loglike,
            model_affine_parts,
        )

        mu_np, sigma_c_np, _vp_coef_names = continuum_prior_arrays(
            pipeline.continuum, continuum_prior or ContinuumPrior())
        mu_j, sig_j = jnp.asarray(mu_np), jnp.asarray(sigma_c_np)
        sel_np = np.flatnonzero(weights_np > 0)
        sel_j = jnp.asarray(sel_np)
        w_S = jnp.asarray(weights_np[sel_np])            # mask/σ weights, > 0
        flux_S = jnp.asarray(np.asarray(spectrum.flux, np.float64)[sel_np])
        inv_var_S = w_S * w_S
        n_wave_full = int(len(spectrum.wave_aa))
        chunk_idx_j = jnp.asarray(pipeline.lsf.chunk_indices_flat) if use_chunked else None
        lsf_base = jnp.asarray(pipeline.lsf(jnp.zeros(n_wave_full, dtype=jnp.float64)))

        def _varpro_solve(model):
            m0_full, M_rows = model_affine_parts(
                model, wave_jax, chunk_idx=chunk_idx_j, lsf_base=lsf_base)
            m0_S = m0_full[sel_j]
            M_S = M_rows[:, sel_j].T
            _, chat, chol_L = marginal_loglike(
                flux_S - m0_S, M_S, inv_var_S, mu_j, sig_j)
            return m0_S, M_S, chat, chol_L

        def residuals_fn(t, _aux):
            model = apply_reparameterizations(_cons, eqx.combine(t, static))
            m0_S, M_S, chat, _ = _varpro_solve(model)
            resid_px = w_S * (m0_S + M_S @ chat - flux_S)
            return jnp.concatenate([resid_px, (chat - mu_j) / sig_j,
                                    constraint_rows(_cons, model, _r_min)])

    if solver is None:
        # Default norm: rms_norm averages scaled per-element residuals instead of
        # taking the max, so a single flat / unconstrained parameter direction
        # doesn't single-handedly block convergence the way optimistix's default
        # max_norm does.
        chosen_norm = norm if norm is not None else optx.rms_norm
        solver_ = optx.LevenbergMarquardt(rtol=rtol, atol=atol, norm=chosen_norm)
    else:
        solver_ = solver

    # Manual LM loop using optimistix's solver primitives directly, so LM
    # trust-region / damping state persists across iterations (a chunked
    # restart-each-chunk approach loses this and stalls). The loop adds two
    # extra termination criteria (ftol, gtol) on top of optimistix's cauchy.

    from optimistix._misc import NoneAux

    # Optimistix's solver.step expects fn to return (out, aux); residuals_fn
    # returns just the residual array, so wrap.
    residuals_with_aux = NoneAux(residuals_fn)
    options: dict = {"jac": "fwd"}
    tags: frozenset = frozenset()
    f_struct, aux_struct = jax.eval_shape(lambda: residuals_with_aux(trainable, None))
    init_state = solver_.init(
        residuals_with_aux, trainable, None, options, f_struct, aux_struct, tags
    )

    # Reason codes — mirror the string constants but kept numeric inside the JIT.
    _R_CONTINUING = 0
    _R_CAUCHY = 1
    _R_FTOL = 2
    _R_GTOL = 3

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

    # Optimistix's solver state contains a FunctionLinearOperator wrapping a
    # jaxpr (non-traceable). Split into dynamic (arrays) and static halves; only
    # the dynamic half is carried through ``lax.while_loop``. Recombine inside
    # the body to call ``solver.step``. This mirrors what optimistix's own
    # ``_iterate`` does internally.
    dynamic_init_state, static_state = eqx.partition(init_state, eqx.is_array)

    @jax.jit
    def _run():
        init_carry = (
            trainable,                    # y
            dynamic_init_state,           # solver state (arrays only)
            jnp.array(jnp.inf),           # prev_loss (only updates on accepted steps)
            jnp.array(0, dtype=jnp.int32),  # prev_num_accepted (for change detection)
            jnp.array(0, dtype=jnp.int32),  # num_steps (LM iterations, including rejected)
            jnp.array(_R_CONTINUING, dtype=jnp.int32),
        )

        def cond_fn(carry):
            _, _, _, _, num_steps, reason_code = carry
            return (reason_code == _R_CONTINUING) & (num_steps < max_steps)

        def body_fn(carry):
            y, dynamic_state, prev_loss, prev_accepted, num_steps, _ = carry
            state = eqx.combine(static_state, dynamic_state)
            new_y, new_state, _aux = solver_.step(
                residuals_with_aux, y, None, options, state, tags
            )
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
            new_dynamic_state, _new_static_state = eqx.partition(new_state, eqx.is_array)
            return (
                new_y,
                new_dynamic_state,
                new_prev_loss,
                new_state.num_accepted_steps.astype(jnp.int32),
                new_steps,
                new_reason,
            )

        return jax.lax.while_loop(cond_fn, body_fn, init_carry)

    final_y, _dynamic_final_state, final_loss_jax, _final_accepted, total_steps_jax, reason_jax = _run()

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

    # Compute Jacobian at the optimum.
    flat_template = fitted_trainable
    flat_vec = _flatten_trainable(flat_template)

    def residuals_from_flat(flat: jax.Array) -> jax.Array:
        t = _unflatten_trainable(flat, flat_template)
        return residuals_fn(t, None)

    if flat_vec.size > 0:
        jac = jax.jacfwd(residuals_from_flat)(flat_vec)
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
            # jacfwd of the reparameterization at the optimum does it; downstream
            # (physical_summary, io) then needs no knowledge of any of this.
            #
            # Flatten with the SAME filter that defined the trainable vector. Filtering
            # by eqx.is_inexact_array instead also flattened the leaves held OUT of the
            # LM -- the VarPro-solved continuum coefficients, frozen absorber leaves --
            # so G gained extra rows, cov_raw grew past the parameter count, and every
            # parameter flattened AFTER the first such leaf (continuum knot locations,
            # wave offsets) read its sigma from the wrong row: measured sigma = 0 for a
            # wave offset under VarPro + ColumnRank. Absorbers, flattened first, were
            # unaffected, which is why ranked fits looked fine.
            def _applied_flat(flat):
                t = _unflatten_trainable(flat, flat_template)
                return _flatten_trainable(
                    eqx.filter(apply_reparameterizations(_cons, eqx.combine(t, static)),
                               filter_fn))

            G = np.asarray(jax.jacfwd(_applied_flat)(flat_vec))
            cov_raw = G @ cov_raw @ G.T
    else:
        jac_np = np.zeros((0, 0))
        cov_raw = np.zeros((0, 0))

    resid_final = np.asarray(residuals_fn(fitted_trainable, None))

    marg_hat = None
    marg_cov = None
    marg_names: tuple = ()
    if marginalize_continuum and joint:
        fitted_pipeline, marg_hat, marg_cov, marg_names = _joint_varpro_writeback(
            fitted_pipeline, _ds)
    elif marginalize_continuum:
        # Conditional continuum solution + covariance at the optimum, and write the
        # (clipped) ĉ back into the returned pipeline so plotting/forward calls see
        # the fitted continuum.
        _, _, chat, chol_L = _varpro_solve(fitted_pipeline)
        n_c = int(chat.shape[0])
        Linv = jax.scipy.linalg.solve_triangular(
            chol_L, jnp.eye(n_c, dtype=chol_L.dtype), lower=True)
        marg_hat = np.asarray(chat)
        marg_cov = np.asarray(Linv.T @ Linv)
        marg_names = _vp_coef_names
        new_pieces = []
        idx0 = 0
        clipped_any = False
        for piece in fitted_pipeline.continuum.pieces:
            nk = len(piece.knot_coef_raw)
            vals = marg_hat[idx0:idx0 + nk]
            idx0 += nk
            lo_c, hi_c = float(piece.coef_bounds[0]), float(piece.coef_bounds[1])
            if np.any(vals < lo_c) or np.any(vals > hi_c):
                clipped_any = True
            new_raw = bounded_inv(jnp.asarray(np.clip(vals, lo_c, hi_c)), lo_c, hi_c)
            new_pieces.append(
                eqx.tree_at(lambda p: p.knot_coef_raw, piece, jnp.asarray(new_raw)))
        if clipped_any:
            _log.warning(
                "VarPro: conditional continuum ĉ falls outside coef_bounds for some "
                "knots; the returned pipeline stores clipped values "
                "(FitResult.continuum_coef_hat keeps the unclipped solution).")
        fitted_pipeline = eqx.tree_at(
            lambda p: p.continuum.pieces, fitted_pipeline, tuple(new_pieces))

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
# JointPipeline helpers: one residual block per dataset, VarPro per dataset
# ----------------------------------------------------------------------------


def _joint_datasets(pipeline, spectra, windows_list, weights_for,
                    marginalize_continuum, continuum_prior) -> list[dict]:
    """Static per-dataset arrays for the joint residual (see tahr.joint).

    The VarPro marginal is block-diagonal across datasets (each dataset's continuum
    coefficients touch only its own pixels), so solving it per dataset is exact."""
    from .linear_marginal import ContinuumPrior, continuum_prior_arrays
    from .lsf import InstrumentLSF

    out = []
    piece_offs = pipeline.piece_offsets()
    for k in range(pipeline.n_datasets):
        sp, lsf = spectra[k], pipeline.lsfs[k]
        w_np = weights_for(sp, windows_list[k])
        chunked = isinstance(lsf, InstrumentLSF)
        d = {"k": k, "w_np": w_np, "w": jnp.asarray(w_np),
             "flux": jnp.asarray(sp.flux), "wave": jnp.asarray(sp.wave_aa),
             "chunked": chunked, "varpro": False}
        if marginalize_continuum and pipeline.continua[k] is not None:
            mu, sig, names = continuum_prior_arrays(
                pipeline.continua[k], continuum_prior or ContinuumPrior(),
                piece_offset=piece_offs[k])
            sel = np.flatnonzero(w_np > 0)
            n_wave = int(len(sp.wave_aa))
            d.update(
                varpro=True, mu=jnp.asarray(mu), sig=jnp.asarray(sig), names=names,
                sel=jnp.asarray(sel), w_S=jnp.asarray(w_np[sel]),
                flux_S=jnp.asarray(np.asarray(sp.flux, np.float64)[sel]),
                chunk_idx=jnp.asarray(lsf.chunk_indices_flat) if chunked else None,
                lsf_base=jnp.asarray(lsf(jnp.zeros(n_wave, dtype=jnp.float64))))
            d["inv_var_S"] = d["w_S"] * d["w_S"]
        out.append(d)
    return out


def _joint_varpro_solve(d, view):
    from .linear_marginal import marginal_loglike, model_affine_parts
    m0_full, M_rows = model_affine_parts(view, d["wave"], chunk_idx=d["chunk_idx"],
                                         lsf_base=d["lsf_base"])
    m0_S = m0_full[d["sel"]]
    M_S = M_rows[:, d["sel"]].T
    _, chat, chol_L = marginal_loglike(d["flux_S"] - m0_S, M_S, d["inv_var_S"],
                                       d["mu"], d["sig"])
    return m0_S, M_S, chat, chol_L


def _joint_dataset_rows(d, view) -> list:
    """This dataset's residual rows: weighted pixels (+ its VarPro prior rows)."""
    if d["varpro"]:
        m0_S, M_S, chat, _ = _joint_varpro_solve(d, view)
        return [d["w_S"] * (m0_S + M_S @ chat - d["flux_S"]), (chat - d["mu"]) / d["sig"]]
    model_flux = view._call_chunked(d["wave"]) if d["chunked"] else view(d["wave"])
    return [d["w"] * (model_flux - d["flux"])]


def _clipped_coef_pieces(pieces, vals):
    """Write knot values into pieces, clipped into each piece's coef_bounds."""
    new_pieces, idx0, clipped_any = [], 0, False
    for piece in pieces:
        nk = len(piece.knot_coef_raw)
        v = vals[idx0:idx0 + nk]
        idx0 += nk
        lo_c, hi_c = float(piece.coef_bounds[0]), float(piece.coef_bounds[1])
        if np.any(v < lo_c) or np.any(v > hi_c):
            clipped_any = True
        new_raw = bounded_inv(jnp.asarray(np.clip(v, lo_c, hi_c)), lo_c, hi_c)
        new_pieces.append(eqx.tree_at(lambda p: p.knot_coef_raw, piece, jnp.asarray(new_raw)))
    return tuple(new_pieces), clipped_any


def _joint_varpro_writeback(fitted, datasets):
    """Per-dataset conditional continuum at the optimum, written into the pipeline;
    returns the GLOBAL (concatenated, block-diagonal) hat/cov/names."""
    hats, covs, names = [], [], []
    clipped = False
    for d in datasets:
        if not d["varpro"]:
            continue
        k = d["k"]
        _, _, chat, chol_L = _joint_varpro_solve(d, fitted.view(k))
        n_c = int(chat.shape[0])
        Linv = jax.scipy.linalg.solve_triangular(chol_L, jnp.eye(n_c, dtype=chol_L.dtype),
                                                 lower=True)
        hat_k = np.asarray(chat)
        hats.append(hat_k)
        covs.append(np.asarray(Linv.T @ Linv))
        names += list(d["names"])
        new_pieces, c = _clipped_coef_pieces(fitted.continua[k].pieces, hat_k)
        clipped |= c
        fitted = eqx.tree_at(lambda p, k=k: p.continua[k].pieces, fitted, new_pieces)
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
    velocity offset, broadening pieces) returns a dict::

        {"value": float (physical),
         "sigma": float (physical, from 1D Jacobian transform of σ_raw),
         "lo": float, "hi": float}

    Continuum knots are summarized as ``"continuum_<i>_knot_<j>"`` entries.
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
