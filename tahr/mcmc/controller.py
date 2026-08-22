"""Windowed convergence controller for the ensemble sampler.

Replaces guessed fixed step counts (``N_STEPS = 12000`` and hope) with measured
stopping: sample in windows, after each window estimate the autocorrelation
time τ, auto-burn ``2·max τ``, compute split-R̂ / bulk-ESS on the post-burn
chain, and stop when ALL of

    max R̂ ≤ rhat_target   AND   min ESS ≥ ess_target   AND   n_steps > tau_factor·max τ

hold (the τ criterion guards against the single-ensemble R̂ optimism — walkers
of one ensemble are correlated, so R̂ alone under-detects non-convergence), or
the ``max_steps`` budget is exhausted — in which case the run reports
``converged=False`` honestly instead of pretending.

Memory: at high dimension long chains get big (400 walkers × 200 params ×
30k steps ≈ 19 GB float64). ``thin_by`` is auto-chosen from
``memory_budget_gb`` when not given; τ/R̂/ESS are computed consistently on the
stored (thinned) chain.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["ConvergenceConfig", "run_windowed"]


@dataclass(frozen=True)
class ConvergenceConfig:
    window: int = 500            # true sampler steps per window
    rhat_target: float = 1.01
    ess_target: float = 400.0    # min bulk ESS across parameters
    tau_factor: float = 50.0     # require stored_steps·thin > tau_factor·max τ·thin
    max_steps: int = 50_000      # hard budget (true steps)
    max_wall_s: float | None = None  # hard budget (seconds); stop CLEANLY at the
                                     # end of the window that crosses it, so an
                                     # unattended run always returns its chain
                                     # instead of being killed by an external
                                     # timeout and losing everything
    min_windows: int = 2
    memory_budget_gb: float = 4.0
    thin_by: int | None = None   # None -> auto from memory budget
    burn_frac_floor: float = 0.25  # fallback burn when τ is not yet estimable


def _auto_thin(cfg: ConvergenceConfig, n_walkers: int, n_params: int) -> int:
    if cfg.thin_by is not None:
        return max(1, int(cfg.thin_by))
    # chain + log_prob + working copies ≈ 3× the raw chain bytes
    bytes_per_stored = 3.0 * n_walkers * (n_params + 1) * 8.0
    max_stored = max(cfg.window, cfg.memory_budget_gb * 1e9 / bytes_per_stored)
    return max(1, int(np.ceil(cfg.max_steps / max_stored)))


def _tau_max(sampler) -> float:
    """Max autocorrelation time over parameters, in STORED-step units; NaN-safe."""
    try:
        tau = np.asarray(sampler.get_autocorr_time(quiet=True), float)
    except Exception:
        return float("nan")
    tau = tau[np.isfinite(tau)]
    return float(np.max(tau)) if tau.size else float("nan")


def run_windowed(sampler, p0, cfg: ConvergenceConfig, *, param_names,
                 compute_diagnostics_fn, progress: bool = False):
    """Drive an ``emcee.EnsembleSampler`` in windows until converged or budget.

    ``compute_diagnostics_fn(samples_named)`` must return a dict containing
    ``max_rhat`` and ``min_ess_bulk`` (the tahr diagnostics wrapper, partially
    applied). Returns ``(chain_post_burn, burn_stored, controller_report)``
    where ``chain_post_burn`` is (n_stored_post, n_walkers, n_params) in
    emcee's native layout and ``burn_stored`` is in stored-step units.
    """
    n_walkers, n_params = p0.shape
    thin = _auto_thin(cfg, n_walkers, n_params)
    window_stored = max(1, int(round(cfg.window / thin)))
    max_stored = max(window_stored, int(cfg.max_steps // thin))

    history: list[dict] = []
    state = p0
    stored = 0
    converged = False
    t0 = time.perf_counter()

    while stored < max_stored:
        step_now = min(window_stored, max_stored - stored)
        state = sampler.run_mcmc(state, step_now, thin_by=thin, progress=progress)
        stored += step_now

        tau = _tau_max(sampler)                          # stored units
        if np.isfinite(tau):
            burn_stored = min(int(np.ceil(2.0 * tau)), int(0.9 * stored))
        else:
            burn_stored = int(cfg.burn_frac_floor * stored)
        chain = sampler.get_chain(discard=burn_stored)   # (n_post, nw, n)
        samples_named = {param_names[i]: chain[:, :, i].T for i in range(n_params)}
        diag = compute_diagnostics_fn(samples_named)

        tau_ok = np.isfinite(tau) and (stored > cfg.tau_factor * tau)
        entry = {
            "true_steps": stored * thin,
            "stored_steps": stored,
            "thin": thin,
            "tau_max_stored": tau if np.isfinite(tau) else None,
            "burn_stored": burn_stored,
            "max_rhat": diag["max_rhat"],
            "min_ess_bulk": diag["min_ess_bulk"],
            "accept": float(np.mean(sampler.acceptance_fraction)),
            "wall_s": time.perf_counter() - t0,
        }
        history.append(entry)
        if progress:
            print(f"[controller] {entry['true_steps']:>7d} steps  "
                  f"R̂={entry['max_rhat']:.3f}  ESS={entry['min_ess_bulk']:.0f}  "
                  f"τ={tau:.1f}  accept={entry['accept']:.2f}", flush=True)

        n_windows = len(history)
        if (n_windows >= cfg.min_windows
                and diag["max_rhat"] <= cfg.rhat_target
                and diag["min_ess_bulk"] >= cfg.ess_target
                and tau_ok):
            converged = True
            stop_reason = "converged"
            break
        if cfg.max_wall_s is not None and entry["wall_s"] >= cfg.max_wall_s:
            stop_reason = "wall_budget"
            if progress:
                print(f"[controller] wall budget {cfg.max_wall_s:.0f}s reached — "
                      "stopping cleanly and returning the chain", flush=True)
            break
    else:
        stop_reason = "max_steps"

    final = history[-1]
    chain_post = sampler.get_chain(discard=final["burn_stored"])
    report = {
        "converged": bool(converged),
        "stop_reason": stop_reason,
        "wall_s": final["wall_s"],
        "config": asdict(cfg),
        "thin": thin,
        "true_steps": final["true_steps"],
        "stored_steps": final["stored_steps"],
        "burn_stored": final["burn_stored"],
        "tau_max_stored": final["tau_max_stored"],
        "history": history,
    }
    return chain_post, final["burn_stored"], report
