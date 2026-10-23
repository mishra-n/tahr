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
    are read from the final solver state.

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
    from .constraints import (apply_reparameterizations, binding_threshold,
                              constraint_rows)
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

    def _rows(model, taus=None):
        """(weighted residual, aux) of a built model; aux holds the VarPro (ĉ, chol L)
        of every marginalized dataset, in dataset order. ``taus`` (one optical-depth
        vector per dataset, at its plan's eval pixels) is the block-sparse Jacobian's
        entry point; None evaluates tau here."""
        parts, aux = [], []
        for i, d in enumerate(_ds):
            view = model.view(d["k"]) if joint else model
            rows, a = _dataset_rows(d, view, None if taus is None else taus[i])
            parts += rows
            if a is not None:
                aux.append(a)
        if _cons:
            parts.append(constraint_rows(_cons, model, _r_min))
        return jnp.concatenate(parts), tuple(aux)

    def rc_fn(t):
        return _rows(apply_reparameterizations(_cons, eqx.combine(t, static)))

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
    _log.debug("least_squares_fit: %d params, Jacobian %s, restricted plans %s",
               n_params, jac_mode, [d["plan"] is not None for d in _ds])
    if jac_mode == "blocksparse":
        def _tau_fn(i):
            def tau_i(t):
                model = eqx.combine(t, static)
                out = []
                for d in _ds:
                    view = model.view(d["k"]) if joint else model
                    out.append(view.absorbers[i].tau(d["plan"].wave_tau(view)))
                return tuple(out)
            return tau_i

        wrapped, out_and_jac = _blocksparse_jacobian(
            lambda taus, t: _rows(eqx.combine(t, static), taus),
            [_tau_fn(i) for i in range(len(pipeline.absorbers))],
            _absorber_index_sets(trainable), trainable)
    elif jac_mode == "dense":
        wrapped, out_and_jac = _dense_jacobian(rc_fn, trainable)
    elif jac_mode != "linearize":
        raise ValueError(f"unknown LM Jacobian mode {jac_mode!r}")

    if solver is None:
        # Default norm: rms_norm averages scaled per-element residuals instead of
        # taking the max, so a single flat / unconstrained parameter direction
        # doesn't single-handedly block convergence the way optimistix's default
        # max_norm does.
        #
        # NOTE (behaviour, deliberately unchanged): the non-VarPro residual keeps one
        # row per spectrum pixel -- zero outside the likelihood mask -- and rms_norm
        # averages the Cauchy test over ALL of them, so that test is diluted by
        # sqrt(n_rows / n_masked) relative to a mask-only residual (7.9x on J0154,
        # 2.3x on [galaxy]). Dropping the zero rows would change when LM stops.
        chosen_norm = norm if norm is not None else optx.rms_norm
        solver_ = optx.LevenbergMarquardt(rtol=rtol, atol=atol, norm=chosen_norm)
    else:
        solver_ = solver

    # Manual LM loop using optimistix's solver primitives directly, so LM
    # trust-region / damping state persists across iterations (a chunked
    # restart-each-chunk approach loses this and stalls). The loop adds two
    # extra termination criteria (ftol, gtol) on top of optimistix's cauchy.
    if jac_mode == "linearize":
        from optimistix._misc import NoneAux
        # Optimistix's solver.step expects fn to return (out, aux).
        lm_fn = NoneAux(lambda t, _aux: rc_fn(t)[0])
    else:
        # The aux (VarPro ĉ, chol L) rides optimistix's has_aux channel, so the final
        # solver state holds it at the optimum alongside the residual and J.
        def lm_fn(t, _args):
            return wrapped(t)
    # Every Gauss-Newton-family solver keeps f_info (residual + Jacobian operator)
    # and aux at its last ACCEPTED iterate -- which is exactly the y it returns.
    read_state = (jac_mode != "linearize"
                  and isinstance(solver_, optx.AbstractGaussNewton))
    options: dict = {"jac": "fwd"}
    tags: frozenset = frozenset()
    if jac_mode == "linearize":
        f_struct, aux_struct = jax.eval_shape(lambda: lm_fn(trainable, None))
    else:
        # Shapes from the jitted (output, J) the JVP rule calls: this traces it once,
        # and optimistix's init and the loop body then reuse that trace.
        (f_struct, aux_struct), _ = jax.eval_shape(out_and_jac,
                                                   _flatten_trainable(trainable))
    init_state = solver_.init(
        lm_fn, trainable, None, options, f_struct, aux_struct, tags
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
                lm_fn, y, None, options, state, tags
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

    (final_y, final_loss_jax, total_steps_jax, reason_jax), at_optimum = _run()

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
    flat_template = fitted_trainable
    flat_vec = _flatten_trainable(flat_template)

    def residuals_from_flat(flat: jax.Array) -> jax.Array:
        return rc_fn(_unflatten_trainable(flat, flat_template))[0]

    if at_optimum is not None and total_steps > 0:
        jac, resid_final, vp_aux = at_optimum
    elif jac_mode == "linearize":
        # The reference path: eager re-evaluation after the loop.
        jac = jax.jacfwd(residuals_from_flat)(flat_vec) if flat_vec.size > 0 else None
        resid_final, vp_aux = rc_fn(fitted_trainable)
    else:
        # A solver without a Gauss-Newton state (or max_steps=0): one call of the
        # jitted (output, J) the JVP rule uses.
        (resid_final, vp_aux), (jac, _) = out_and_jac(flat_vec)

    if flat_vec.size > 0:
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

            G = np.asarray(jax.jit(jax.jacfwd(_applied_flat))(flat_vec))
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


def _fit_datasets(pipeline, spectra, windows_list, weights_for,
                  marginalize_continuum, continuum_prior) -> list[dict]:
    """Static per-dataset arrays for the LM residual (see tahr.joint).

    The VarPro marginal is block-diagonal across datasets (each dataset's continuum
    coefficients touch only its own pixels), so solving it per dataset is exact.

    ``plan`` is the dataset's :class:`tahr.restricted.RestrictedPlan` (the model at
    the likelihood pixels only, exact), or None where it declines the geometry --
    then the full-grid path below is used."""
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
        d = {"k": k, "w_np": w_np, "w": jnp.asarray(w_np),
             "flux": jnp.asarray(sp.flux), "wave": jnp.asarray(sp.wave_aa),
             "chunked": isinstance(lsf, InstrumentLSF), "varpro": varpro,
             "n_wave": n_wave, "sel": jnp.asarray(sel), "w_S": jnp.asarray(w_np[sel]),
             "flux_S": jnp.asarray(np.asarray(sp.flux, np.float64)[sel]),
             "plan": build_restricted_plan(lsf, sp.wave_aa, sel,
                                           cont if varpro else None)}
        if varpro:
            mu, sig, names = continuum_prior_arrays(
                cont, continuum_prior or ContinuumPrior(), piece_offset=piece_offs[k])
            d.update(mu=jnp.asarray(mu), sig=jnp.asarray(sig), names=names,
                     inv_var_S=d["w_S"] * d["w_S"])
            if d["plan"] is None:
                d.update(
                    chunk_idx=(jnp.asarray(lsf.chunk_indices_flat) if d["chunked"]
                               else None),
                    lsf_base=jnp.asarray(lsf(jnp.zeros(n_wave, dtype=jnp.float64))))
        out.append(d)
    return out


def _dataset_rows(d, view, tau=None):
    """``(row blocks, aux)`` of one dataset: weighted pixels (+ its VarPro prior rows),
    and ``(ĉ, chol L)`` under VarPro (else None).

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
            m0_full, M_rows = model_affine_parts(view, d["wave"], chunk_idx=d["chunk_idx"],
                                                 lsf_base=d["lsf_base"])
            m0_S = m0_full[d["sel"]]
            M_S = M_rows[:, d["sel"]].T
        _, chat, chol_L = marginal_loglike(d["flux_S"] - m0_S, M_S, d["inv_var_S"],
                                           d["mu"], d["sig"])
        return ([d["w_S"] * (m0_S + M_S @ chat - d["flux_S"]), (chat - d["mu"]) / d["sig"]],
                (chat, chol_L))
    if plan is not None:
        model_S = plan.model_at_sel_from_tau(view, plan.tau(view) if tau is None else tau)
        r_S = d["w_S"] * (model_S - d["flux_S"])
        return [jnp.zeros(d["n_wave"], r_S.dtype).at[d["sel"]].set(r_S)], None
    model_flux = view._call_chunked(d["wave"]) if d["chunked"] else view(d["wave"])
    return [d["w"] * (model_flux - d["flux"])], None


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
# Jacobians of the LM residual
# ----------------------------------------------------------------------------


def _with_dense_jvp(primal, out_and_jac):
    """``primal(t) -> (residual, aux)`` wrapped in a ``custom_jvp`` whose JVP is
    ``J @ dt``, with ``(output, J)`` from ``out_and_jac(flat_params)``.

    ``out_and_jac`` is jitted and built once per fit: optimistix traces the JVP rule
    twice (its ``init`` and the loop body), and :func:`least_squares_fit` takes the
    residual's shape from it as well, so the expensive trace -- the model's JVP along
    every parameter -- happens once and is reused from JAX's trace cache."""
    f = jax.custom_jvp(primal)

    @f.defjvp
    def _f_jvp(primals, tangents):
        (t,), (dt,) = primals, tangents
        out, J = out_and_jac(_flatten_trainable(t))
        d = _flatten_trainable(dt)
        return out, jax.tree_util.tree_map(lambda Jl: Jl @ d, J)

    return f


def _dense_jacobian(rc_fn, template):
    """``rc_fn(t) -> (residual, aux)`` wrapped in a ``custom_jvp`` whose JVP is
    ``J @ dt``, with the dense Jacobian ``J`` formed in the PRIMAL pass (a vmap of
    jvp over the parameter basis -- exactly what ``jax.jacfwd`` does). Returns
    ``(wrapped, out_and_jac)``; see :func:`_with_dense_jvp`.

    Optimistix linearizes the residual every LM iteration and keeps the
    linearization's saved residuals -- every chunk pixel's Voigt and LSF
    intermediates -- in the solver state that the while loop carries (twice: the
    f_info and the descent state). That is what took the [galaxy] DLA LM past 6 GB
    and the GTO LM to 34 GB. Under this rule the only thing ``jax.linearize`` saves
    is ``J`` (n_rows x n_params); the operator the QR step materializes is a matmul
    with it; and the final state hands back J, the residual and the aux (VarPro ĉ,
    chol L) at the optimum, with no post-fit evaluation. Same derivatives, same LM
    algorithm: equal to rounding."""
    def rc_flat(flat):
        return rc_fn(_unflatten_trainable(flat, template))

    @jax.jit
    def out_and_jac(x):
        basis = jnp.eye(x.shape[0], dtype=x.dtype)
        return jax.vmap(lambda v: jax.jvp(rc_flat, (x,), (v,)), out_axes=(None, -1))(basis)

    return _with_dense_jvp(rc_fn, out_and_jac), out_and_jac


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
    """As :func:`_dense_jacobian`, for a residual ``g(tau(t), t)`` whose optical depth
    is a sum over absorbers, ``tau = sum_i tau_i(t)`` (a tuple: one vector per
    dataset). By the chain rule

        J = dg/dtau . sum_i dtau_i/dtheta  +  dg/dtheta |_tau

    and ``dtau_i/dtheta`` is nonzero only on ``index_sets[i]`` (the absorber's own
    parameters and the wave offsets). So each absorber's Voigt -- the expensive part
    -- is pushed forward along its own few parameters instead of along all n_params
    basis tangents as ``jax.jacfwd`` does, and only the post-Voigt map g (exp,
    continuum, LSF, VarPro solve, constraint rows) is pushed along all n_params
    columns. Exact: the same derivatives, summed in a different order. Returns
    ``(wrapped, out_and_jac)``; see :func:`_with_dense_jvp`."""
    def unflat(flat):
        return _unflatten_trainable(flat, template)

    def _sum(parts):
        acc = parts[0]
        for p in parts[1:]:
            acc = tuple(a + b for a, b in zip(acc, p))
        return acc

    @jax.jit
    def out_and_jac(x):
        t = unflat(x)
        n = x.shape[0]
        eye = jnp.eye(n, dtype=x.dtype)
        taus, T = [], None
        for tf, idx in zip(tau_fns, index_sets):
            if idx.size == 0:
                taus.append(tf(t))
                continue
            ti, Ti = jax.vmap(
                lambda v, tf=tf: jax.jvp(lambda ff: tf(unflat(ff)), (x,), (v,)),
                out_axes=(None, -1))(eye[idx])
            taus.append(ti)
            if T is None:
                T = tuple(jnp.zeros((a.shape[0], n), x.dtype) for a in ti)
            T = tuple(Tk.at[:, idx].add(Tik) for Tk, Tik in zip(T, Ti))
        tau = _sum(taus)
        if T is None:
            T = tuple(jnp.zeros((a.shape[0], n), x.dtype) for a in tau)
        return jax.vmap(
            lambda vx, vt: jax.jvp(lambda ta, xx: g_fn(ta, unflat(xx)), (tau, x),
                                   (vt, vx)),
            in_axes=(0, -1), out_axes=(None, -1))(eye, T)

    def primal(t):
        return g_fn(_sum([tf(t) for tf in tau_fns]), t)

    return _with_dense_jvp(primal, out_and_jac), out_and_jac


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
