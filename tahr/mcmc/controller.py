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

__all__ = ["ConvergenceConfig", "judge_merged", "run_windowed"]


@dataclass(frozen=True)
class ConvergenceConfig:
    """Stopping rule and memory policy for ``mcmc_fit(..., n_steps="auto")``.

    After every window the controller estimates the autocorrelation time τ (in
    stored steps), discards ``min(ceil(2·τ), 0.9·stored)`` stored steps as burn-in
    (``burn_frac_floor·stored`` while τ is not yet estimable) and computes split-R̂
    and bulk ESS on the rest. It stops as converged once at least ``min_windows``
    windows have run and all three criteria hold; otherwise it stops at
    ``max_steps`` or ``max_wall_s`` with ``converged=False``.

    Parameters
    ----------
    window : int, default 500
        True sampler steps per window (rounded to a whole number of stored steps
        after thinning).
    rhat_target : float, default 1.01
        Converged requires max split-R̂ ≤ this, over ``rhat_params`` if given,
        else over every sampled parameter.
    ess_target : float, default 400.0
        Converged requires the minimum bulk ESS over ALL parameters ≥ this.
    tau_factor : float, default 50.0
        Converged requires the stored chain to be longer than ``tau_factor·max τ``
        (both in stored steps). Walkers of one ensemble are correlated, so R̂ alone
        under-detects non-convergence; this guards against that.
    max_steps : int, default 50000
        Budget in true sampler steps (burn-in included).
    max_wall_s : float or None, default None
        Wall-clock budget in seconds. The run stops cleanly at the end of the
        window that crosses it and returns its chain, so an unattended run is not
        lost to an external timeout.
    rhat_params : tuple of str or None, default None
        Names of the parameters the R̂ criterion applies to (None: all). The R̂ of
        the excluded parameters is still computed and reported. Use it when the
        data leave a genuine degeneracy, e.g. the column density–Doppler parameter
        trade-off of a saturated or very weak line: that marginal's R̂ may never
        reach the target however long the chain runs, and gating on it would keep
        a run going long after the constrained quantities have converged. Unknown
        names raise ``ValueError``.
    min_windows : int, default 2
        Minimum number of windows before the run may stop as converged.
    memory_budget_gb : float, default 4.0
        Used to choose ``thin_by`` automatically: the chain, its log-probabilities
        and working copies (about 3x the raw chain) must fit in this budget at
        ``max_steps``.
    thin_by : int or None, default None
        Store every ``thin_by``-th step; None chooses it from
        ``memory_budget_gb``. τ, R̂ and ESS are computed on the stored chain.
    burn_frac_floor : float, default 0.25
        Fraction of the stored chain discarded as burn-in while τ cannot be
        estimated yet.
    check_spacing : float or None, default None
        None checks after every window. A number skips the check after a window until
        the sampling time since the last check is this many times what that check
        cost (20 keeps checking below about 5% of the run), and computes only the R̂
        and bulk ESS the rule uses. The rule itself is unchanged and is only looked
        at less often, so a run can stop later than with None, never earlier. The
        last window of a budget is always checked.
    checkpoint_every_s : float or None, default None
        Seconds between checkpoints; None writes one at every check.
    """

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
    # Apply rhat_target to THESE parameters only (None -> every parameter). An
    # absorption fit can carry a genuine N-b curve-of-growth degeneracy: for a
    # saturated or weak line, column trades against broadening along a ridge the DATA
    # do not resolve, so that marginal's R-hat never reaches 1.01 however long the
    # chain runs -- and testing max_rhat over ALL parameters lets one such direction
    # veto the entire run (a chain can meet its targets for the constrained quantities
    # and then run for many more hours chasing an R-hat that cannot move). Naming the
    # constrained parameters here stops the run when it is genuinely done. The excluded
    # parameters' R-hat is still computed and reported -- the point is to stop
    # correctly, not to stop looking.
    rhat_params: tuple[str, ...] | None = None
    min_windows: int = 2
    memory_budget_gb: float = 4.0
    thin_by: int | None = None   # None -> auto from memory budget
    burn_frac_floor: float = 0.25  # fallback burn when τ is not yet estimable
    check_spacing: float | None = None       # None: check after every window
    checkpoint_every_s: float | None = None  # None: checkpoint at every check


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


def judge_merged(samples_named: dict, cfg: ConvergenceConfig, compute_diagnostics_fn) -> dict:
    """The controller's stopping rule applied to an already-assembled chain.

    ``samples_named`` maps name -> (n_walkers, n_stored) post-burn samples, e.g. every saved
    segment of a resumed chain concatenated along the step axis. Same three criteria as
    ``run_windowed``: gated max R-hat <= rhat_target, min bulk ESS >= ess_target, and
    stored length > tau_factor * max tau (tau measured per parameter on the whole chain).
    """
    import emcee

    names = list(samples_named)
    diag = compute_diagnostics_fn(samples_named)
    gate = [n for n in (cfg.rhat_params or names) if n in diag["r_hat"]] or names
    gate_rhat = float(max(diag["r_hat"][n] for n in gate))
    taus = [float(emcee.autocorr.integrated_time(np.asarray(samples_named[n]).T[:, :, None],
                                                  quiet=True)[0]) for n in names]
    tau = float(np.nanmax(taus))
    stored = int(np.asarray(samples_named[names[0]]).shape[1])
    converged = (gate_rhat <= cfg.rhat_target and diag["min_ess_bulk"] >= cfg.ess_target
                 and stored > cfg.tau_factor * tau)
    return {"converged": bool(converged), "gate_rhat": gate_rhat, "max_rhat": float(diag["max_rhat"]),
            "min_ess_bulk": float(diag["min_ess_bulk"]), "tau_max_stored": tau,
            "stored_steps": stored, "diagnostics": diag}


def run_windowed(sampler, p0, cfg: ConvergenceConfig, *, param_names,
                 compute_diagnostics_fn, progress: bool = False, merged_check_fn=None,
                 checkpoint_fn=None):
    """Drive an ``emcee.EnsembleSampler`` in windows until converged or budget.

    ``compute_diagnostics_fn(samples_named)`` must return a dict containing
    ``max_rhat`` and ``min_ess_bulk`` (the tahr diagnostics wrapper, partially
    applied). Returns ``(chain_post_burn, burn_stored, controller_report)``
    where ``chain_post_burn`` is (n_stored_post, n_walkers, n_params) in
    emcee's native layout and ``burn_stored`` is in stored-step units.

    ``checkpoint_fn(chain_post_burn, final_y, entry)``, if given, is called after EVERY
    window (or every ``cfg.checkpoint_every_s`` seconds) with the post-burn chain so far
    (same layout as the return value), the
    ensemble's current state (n_walkers, n_params; y-space) and that window's history
    entry, so a caller can save a resumable checkpoint and the run can be killed at any
    time losing at most one window. A failing checkpoint is reported, never fatal.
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
    n_windows = 0                # windows sampled, checked or not
    since_check = check_cost = 0.0
    last_checkpoint = t0

    def save(chain, entry):
        nonlocal last_checkpoint
        try:
            checkpoint_fn(chain, np.asarray(sampler.get_last_sample().coords, dtype=float),
                          dict(entry))
        except Exception as exc:  # noqa: BLE001 -- a checkpoint must never kill a run
            print(f"[controller] WARNING checkpoint failed: {exc!r}", flush=True)
        last_checkpoint = time.perf_counter()

    def checkpoint_due():
        return (cfg.checkpoint_every_s is None
                or time.perf_counter() - last_checkpoint >= cfg.checkpoint_every_s)

    while stored < max_stored:
        step_now = min(window_stored, max_stored - stored)
        t_window = time.perf_counter()
        state = sampler.run_mcmc(state, step_now, thin_by=thin, progress=progress)
        stored += step_now
        n_windows += 1
        t_check = time.perf_counter()
        since_check += t_check - t_window
        over_budget = cfg.max_wall_s is not None and t_check - t0 >= cfg.max_wall_s
        if (cfg.check_spacing is not None and history and not over_budget and stored < max_stored
                and since_check < cfg.check_spacing * check_cost):
            if checkpoint_fn is not None and cfg.checkpoint_every_s is not None and checkpoint_due():
                # the last check's burn-in as the same FRACTION of the longer chain (never less than it
                # dropped then); tau, R-hat and ESS in the entry are those of that check
                h = history[-1]
                burn = -(-h["burn_stored"] * stored // h["stored_steps"])
                save(sampler.get_chain(discard=burn),
                     {**h, "true_steps": stored * thin, "stored_steps": stored, "burn_stored": burn,
                      "accept": float(np.mean(sampler.acceptance_fraction)),
                      "wall_s": time.perf_counter() - t0})
            continue

        tau = _tau_max(sampler)                          # stored units
        if np.isfinite(tau):
            burn_stored = min(int(np.ceil(2.0 * tau)), int(0.9 * stored))
        else:
            burn_stored = int(cfg.burn_frac_floor * stored)
        chain = sampler.get_chain(discard=burn_stored)   # (n_post, nw, n)
        samples_named = {param_names[i]: chain[:, :, i].T for i in range(n_params)}
        diag = compute_diagnostics_fn(samples_named)

        # The R-hat the STOPPING RULE tests. With cfg.rhat_params set it covers only those
        # parameters; diag["max_rhat"] (over everything) is still recorded and printed, so
        # a data-limited ridge stays visible instead of silently vetoing the run.
        gate_rhat = diag["max_rhat"]
        excluded_rhat = None
        if cfg.rhat_params:
            sel = [p for p in cfg.rhat_params if p in samples_named]
            missing = [p for p in cfg.rhat_params if p not in samples_named]
            if missing:
                raise ValueError(
                    f"ConvergenceConfig.rhat_params names parameters that are not sampled: "
                    f"{missing}. Known names: {sorted(samples_named)[:8]}...")
            rest = [k for k in samples_named if k not in set(sel)]
            per_name = diag.get("r_hat")         # R-hat is computed per parameter: no need to redo it
            if per_name is None:
                per_name = {k: compute_diagnostics_fn({k: v})["max_rhat"]
                            for k, v in samples_named.items()}
            gate_rhat = float(max(per_name[k] for k in sel))
            if rest:
                excluded_rhat = float(max(per_name[k] for k in rest))

        tau_ok = np.isfinite(tau) and (stored > cfg.tau_factor * tau)
        entry = {
            "true_steps": stored * thin,
            "stored_steps": stored,
            "thin": thin,
            "tau_max_stored": tau if np.isfinite(tau) else None,
            "burn_stored": burn_stored,
            "max_rhat": diag["max_rhat"],
            "gate_rhat": float(gate_rhat),
            "excluded_max_rhat": (float(excluded_rhat)
                                  if excluded_rhat is not None else None),
            "min_ess_bulk": diag["min_ess_bulk"],
            "accept": float(np.mean(sampler.acceptance_fraction)),
            "wall_s": time.perf_counter() - t0,
        }
        history.append(entry)
        if progress:
            print(f"[controller] {entry['true_steps']:>7d} steps  "
                  f"R̂={entry['max_rhat']:.3f}  ESS={entry['min_ess_bulk']:.0f}  "
                  f"τ={tau:.1f}  accept={entry['accept']:.2f}"
                  + (f"  [gate R̂={gate_rhat:.3f}, excluded max R̂="
                     f"{excluded_rhat:.3f}]" if cfg.rhat_params else ""), flush=True)

        t_saved = time.perf_counter()
        if checkpoint_fn is not None and (checkpoint_due() or over_budget or stored >= max_stored):
            save(chain, entry)
        t_saved = time.perf_counter() - t_saved          # not part of the cost of checking

        if merged_check_fn is not None:
            m = merged_check_fn(chain)
            entry["merged"] = {k: v for k, v in m.items() if k != "diagnostics"}
            if progress:
                print(f"[controller]   merged with earlier segments: {m['stored_steps']} stored  "
                      f"gate R̂={m['gate_rhat']:.3f}  ESS={m['min_ess_bulk']:.0f}  "
                      f"τ={m['tau_max_stored']:.1f}  -> "
                      f"{'CONVERGED' if m['converged'] else 'not yet'}", flush=True)
            if m["converged"]:
                converged = True
                stop_reason = "converged_merged"
                break

        check_cost = time.perf_counter() - t_check - t_saved
        since_check = 0.0
        if (n_windows >= cfg.min_windows
                and gate_rhat <= cfg.rhat_target
                and diag["min_ess_bulk"] >= cfg.ess_target
                and tau_ok):
            converged = True
            stop_reason = "converged"
            break
        if over_budget or (cfg.max_wall_s is not None and entry["wall_s"] >= cfg.max_wall_s):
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
        "n_windows": n_windows,
        "n_checks": len(history),
        "history": history,
    }
    return chain_post, final["burn_stored"], report
