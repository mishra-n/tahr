"""MCMCResult — carries posterior samples + diagnostics. Field names match what
``tahr.plotting`` reads (``samples_physical``, ``samples_raw``, ``samples_raw_named``,
``free_param_names``, ``free_param_uses_log``, ``main_absorber_indices``,
``diagnostics``) so the corner/diagnostics plotters work on it directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..pipeline import AbsorptionPipeline

__all__ = ["MCMCResult", "physical_samples_summary"]


@dataclass(frozen=True)
class MCMCResult:
    """Posterior samples and diagnostics from :func:`tahr.mcmc_fit`.

    All sample arrays hold the post-burn chain, ``n_samples`` stored steps per
    walker (thinned when the convergence controller thins).

    Attributes
    ----------
    samples_physical : dict of str -> ndarray, shape ``(n_walkers, n_samples)``
        Samples on the SAMPLING AXIS: log10 of the value for column densities
        (cm^-2) and temperatures (K), the physical value otherwise (km/s, Å,
        flux units). This is the natural corner-plot axis; take ``10**`` for
        linear N or T.
    samples_raw : ndarray, shape ``(n_walkers, n_samples, n_params)``
        The same samples in the pipeline's raw (unconstrained) space, in
        ``free_param_names`` order.
    samples_raw_named : dict of str -> ndarray, shape ``(n_walkers, n_samples)``
        ``samples_raw`` split by parameter name.
    free_param_names : tuple of str
        Sampled parameter names, in sampling order.
    free_param_bounds : tuple of (float, float)
        Sampling box per parameter in PHYSICAL units (not log10).
    free_param_uses_log : tuple of bool
        True where the sampling axis is log10.
    diagnostics : dict
        From :func:`tahr.mcmc.diagnostics.compute_diagnostics` (``r_hat``,
        ``ess_bulk``, ``ess_tail``, ``max_rhat``, ``min_ess_bulk``,
        ``accept_prob``, ``prior_spec``, ``ordering_notes``, ...), plus
        ``"backend"`` (the evaluation backend used) and, with
        ``n_steps="auto"``, ``"controller"`` (convergence verdict, stop reason,
        per-window history).
    init_pipeline : AbsorptionPipeline or JointPipeline
        The pipeline that was sampled.
    main_absorber_indices : tuple of int
        Absorbers the plotting helpers treat as the system of interest.
    sampler_name : str, default "emcee"
        Sampler that produced the chain.
    n_walkers : int
        Ensemble size.
    n_steps : int
        True sampler steps taken, burn-in included.
    burn : int
        True steps discarded as burn-in.
    n_eval : int
        Log-posterior evaluations during sampling (``n_walkers * n_steps``).
    wall_s : float
        Wall-clock time of the sampling loop, in seconds (excludes building the
        problem and converting the chain).
    ordered_groups : tuple of OrderedGroup
        Ordering constraints that were applied.
    log_prob : ndarray, shape ``(n_walkers, n_samples)``, or None
        Log-posterior per sample when ``store_log_prob=True``.
    continuum_samples : dict of str -> ndarray, shape ``(n_draws,)``, or None
        With ``marginalize_continuum=True``: exact draws of the integrated-out
        continuum coefficients from their conditional posterior, at a random
        subset of the samples. None otherwise.
    final_y : ndarray, shape ``(n_walkers, n_params)``, or None
        Final ensemble state in the unconstrained sampling space. Pass it back
        as ``mcmc_fit(init_y=final_y, init_y_names=free_param_names)`` to
        continue the chain.
    """

    # sampling-axis samples (log10 for N/T, linear else) — the natural corner axis
    samples_physical: dict[str, np.ndarray]        # name -> (n_walkers, n_samples)
    samples_raw: np.ndarray                         # (n_walkers, n_samples, n_params), pipeline raw
    samples_raw_named: dict[str, np.ndarray]
    free_param_names: tuple[str, ...]
    free_param_bounds: tuple[tuple[float, float], ...]
    free_param_uses_log: tuple[bool, ...]
    diagnostics: dict[str, Any]
    init_pipeline: AbsorptionPipeline
    main_absorber_indices: tuple[int, ...]
    # emcee-specific extras
    sampler_name: str = "emcee"
    n_walkers: int = 0
    n_steps: int = 0
    burn: int = 0
    n_eval: int = 0
    wall_s: float = float("nan")
    ordered_groups: tuple = ()
    log_prob: np.ndarray | None = None
    # marginalize_continuum=True: exact conditional-posterior draws of the
    # (analytically integrated-out) continuum coefficients, over a thinned subset
    # of the chain. dict name -> (n_draws,); None when not marginalizing.
    continuum_samples: dict[str, np.ndarray] | None = None
    # final ensemble state in y-space (n_walkers, n_params): pass it back as mcmc_fit's
    # ``init_y`` (with ``init_y_names=free_param_names``) to continue the chain
    final_y: np.ndarray | None = None


def physical_samples_summary(result: MCMCResult, *, q=(0.16, 0.5, 0.84)) -> dict[str, dict]:
    """Per-parameter posterior summary on the sampling axis (log10 for N and T).

    Walkers and steps are pooled.

    Parameters
    ----------
    result : MCMCResult
        Output of :func:`tahr.mcmc_fit`.
    q : sequence of float, default (0.16, 0.5, 0.84)
        Increasing quantile levels. The first, middle and last are reported under
        the keys ``"q16"``, ``"median"`` and ``"q84"`` whatever their values.

    Returns
    -------
    dict of str -> dict
        Per parameter name: ``median``, ``q16``, ``q84``, ``mean``, ``std`` (all on
        the sampling axis) and ``is_log`` (True if that axis is log10).

    Notes
    -----
    These are summaries of the marginal posterior. Whether a parameter is
    actually measured, or its interval is set by the prior box, must be checked
    separately (e.g. against ``result.free_param_bounds``).
    """
    out: dict[str, dict] = {}
    uses_log = dict(zip(result.free_param_names, result.free_param_uses_log))
    for name, samples in result.samples_physical.items():
        flat = np.asarray(samples).reshape(-1)
        qs = np.quantile(flat, q)
        out[name] = {
            "median": float(qs[len(q) // 2]),
            "q16": float(qs[0]),
            "q84": float(qs[-1]),
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
            "is_log": bool(uses_log.get(name, False)),
        }
    return out
