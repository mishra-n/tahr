"""MCMCResult — carries posterior samples + diagnostics. Field names match what
``tahr.plotting`` reads (``samples_physical``, ``samples_raw``, ``samples_raw_named``,
``free_param_names``, ``free_param_uses_log``, ``main_absorber_indices``,
``diagnostics``) so the existing corner/diagnostics plotters work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..pipeline import AbsorptionPipeline

__all__ = ["MCMCResult", "physical_samples_summary"]


@dataclass(frozen=True)
class MCMCResult:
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
    """Per-parameter posterior quantiles on the sampling axis (log10 for N/T)."""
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
