"""Posterior sampling of a :class:`CloudModel` with emcee.

:class:`CloudyProblem` wraps a model and its observations into the two vectorised
targets a sampler needs: ``log_posterior_x(theta)`` on the physical box and
``log_posterior_y(y)`` on the unbounded ``y`` axis (``x = lo + (hi - lo) * expit(y)`` with
the log-Jacobian added, the same box transform ``tahr.mcmc`` uses so walkers never hit a
wall). :func:`fit_cloudy` runs ``emcee`` with the differential-evolution move set and,
for ``n_steps="auto"``, tahr's windowed convergence controller (R-hat / ESS / tau gate);
the result is duck-typed to :class:`tahr.MCMCResult` so ``tahr.plotting.plot_corner``
and ``physical_samples_summary`` work on it unchanged.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import expit, logit

from .likelihood import LikelihoodTerms
from .model import CloudModel
from .observations import SystemObs

__all__ = ["CloudyProblem", "CloudyResult", "fit_cloudy", "summarize", "add_predicted_ions"]

_EPS = 1e-12


class CloudyProblem:
    """Vectorised log-posterior of a :class:`CloudModel` given a :class:`SystemObs`."""

    ordering_notes: tuple = ()
    derived_broadening: tuple = ()

    def __init__(self, model: CloudModel, obs: SystemObs):
        self.model = model
        self.obs = obs
        self.terms = LikelihoodTerms(obs, model.keys)
        self.n_params = model.n_params
        self.param_names = model.param_names
        self.bounds = np.asarray(model.bounds, dtype=float)
        self.lo = self.bounds[:, 0]
        self.hi = self.bounds[:, 1]
        self.width = self.hi - self.lo
        self.prior_spec = model.prior_spec()

    # ------------------------------------------------------------------ x-space
    def log_likelihood_x(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        return self.terms(self.model.predict(theta))

    def log_posterior_x(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        lp = self.model.log_prior(theta)
        out = np.full(theta.shape[0], -np.inf, dtype=float)
        ok = np.isfinite(lp)
        if np.any(ok):
            out[ok] = lp[ok] + self.terms(self.model.predict(theta[ok]))
        return out

    # ------------------------------------------------------------------ y-space
    def y_to_x(self, y: np.ndarray) -> np.ndarray:
        return self.lo + self.width * expit(np.asarray(y, dtype=float))

    def x_to_y(self, x: np.ndarray) -> np.ndarray:
        p = (np.asarray(x, dtype=float) - self.lo) / self.width
        return logit(np.clip(p, _EPS, 1.0 - _EPS))

    def log_jacobian_y(self, y: np.ndarray) -> np.ndarray:
        y = np.atleast_2d(np.asarray(y, dtype=float))
        sig = expit(y)
        with np.errstate(divide="ignore"):
            lj = np.log(self.width)[None, :] + np.log(sig) + np.log1p(-sig)
        return np.sum(lj, axis=1)

    def log_posterior_y(self, y: np.ndarray) -> np.ndarray:
        y = np.atleast_2d(np.asarray(y, dtype=float))
        return self.log_posterior_x(self.y_to_x(y)) + self.log_jacobian_y(y)

    # ------------------------------------------------------------------ initialisation
    def find_start(self, n: int = 4096, seed: int = 0, *, batch: int = 4096, refine: bool = True,
                   n_refine: int = 4, maxiter: int = 3000) -> np.ndarray:
        """A good starting point: the best of ``n`` Sobol points in the box, then (``refine``)
        a derivative-free local optimisation (Nelder-Mead in ``y`` space, so the box is never
        left) from the ``n_refine`` best scan points. Cheap (~1 s) and it removes most of the
        burn-in that a 10-20 parameter multi-phase model otherwise needs.
        """
        from scipy.stats import qmc

        m = int(math.ceil(math.log2(max(n, 2))))
        u = qmc.Sobol(d=self.n_params, scramble=True, seed=seed).random_base2(m)[:n]
        theta = self.lo + self.width * u
        lp_all = np.empty(theta.shape[0])
        for i in range(0, theta.shape[0], batch):
            lp_all[i:i + batch] = self.log_posterior_x(theta[i:i + batch])
        finite = np.isfinite(lp_all)
        if not finite.any():
            raise RuntimeError("no finite log-posterior found in the prior box; check the grid coverage and the observations")
        order = np.argsort(-np.where(finite, lp_all, -np.inf))
        best = theta[order[0]].copy()
        best_lp = float(lp_all[order[0]])
        if refine:
            from scipy.optimize import minimize

            def neg(y):
                v = self.log_posterior_y(y[None, :])[0]
                return -v if np.isfinite(v) else 1e300

            for j in order[: max(1, n_refine)]:
                if not np.isfinite(lp_all[j]):
                    continue
                y0 = self.x_to_y(theta[j])
                res = minimize(neg, y0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-6})
                x = self.y_to_x(res.x)
                lp = float(self.log_posterior_x(x[None, :])[0])
                if np.isfinite(lp) and lp > best_lp:
                    best_lp, best = lp, x
        return best


@dataclass
class CloudyResult:
    """Posterior samples plus derived quantities. Field names mirror :class:`tahr.MCMCResult`."""

    samples_physical: dict[str, np.ndarray]
    samples_raw: np.ndarray
    samples_raw_named: dict[str, np.ndarray]
    free_param_names: tuple[str, ...]
    free_param_bounds: tuple[tuple[float, float], ...]
    free_param_uses_log: tuple[bool, ...]
    diagnostics: dict[str, Any]
    derived: dict[str, np.ndarray] = field(default_factory=dict)
    predicted: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict[str, dict[str, float]] = field(default_factory=dict)
    model_spec: dict[str, Any] = field(default_factory=dict)
    obs_spec: dict[str, Any] = field(default_factory=dict)
    grid_meta: dict[str, Any] = field(default_factory=dict)
    sampler_name: str = "emcee"
    n_walkers: int = 0
    n_steps: int = 0
    burn: int = 0
    n_eval: int = 0
    wall_s: float = float("nan")
    log_prob: np.ndarray | None = None
    derived_thin: int = 1
    main_absorber_indices: tuple[int, ...] = ()
    init_pipeline: Any = None

    @property
    def n_samples(self) -> int:
        return int(self.samples_raw.shape[1])

    @property
    def last_state(self) -> np.ndarray:
        """``(n_walkers, n_params)`` y-space ensemble state for ``fit_cloudy(init_y=...)``."""
        return np.asarray(self.samples_raw[:, -1, :])

    @property
    def converged(self) -> bool | None:
        ctrl = self.diagnostics.get("controller")
        return None if ctrl is None else bool(ctrl.get("converged"))

    def flat(self, name: str) -> np.ndarray:
        for src in (self.samples_physical, self.derived, self.predicted):
            if name in src:
                return np.asarray(src[name]).reshape(-1)
        raise KeyError(f"{name!r} is neither a parameter, a derived quantity nor a predicted column")

    def names(self) -> dict[str, list[str]]:
        return {"params": list(self.samples_physical), "derived": list(self.derived), "predicted": list(self.predicted)}


def _quantile_summary(flat: np.ndarray, q=(0.16, 0.5, 0.84)) -> dict[str, float]:
    flat = np.asarray(flat, dtype=float).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return {"median": np.nan, "q16": np.nan, "q84": np.nan, "mean": np.nan, "std": np.nan, "q05": np.nan, "q95": np.nan}
    qs = np.quantile(flat, list(q) + [0.05, 0.95])
    return {"median": float(qs[1]), "q16": float(qs[0]), "q84": float(qs[2]), "mean": float(np.mean(flat)),
            "std": float(np.std(flat)), "q05": float(qs[3]), "q95": float(qs[4])}


def summarize(result: CloudyResult, *, q=(0.16, 0.5, 0.84)) -> dict[str, dict[str, float]]:
    """Quantiles of every parameter, derived quantity and predicted column (``is_log`` False)."""
    out: dict[str, dict[str, float]] = {}
    for src in (result.samples_physical, result.derived, result.predicted):
        for name, arr in src.items():
            d = _quantile_summary(arr, q)
            d["is_log"] = False
            out[name] = d
    return out


def fit_cloudy(
    model: CloudModel,
    obs: SystemObs,
    *,
    n_walkers: int | None = None,
    n_steps: int | str = "auto",
    burn: int | None = None,
    moves: str = "de",
    convergence=None,
    init_jitter: float = 0.05,
    seed: int = 0,
    progress: bool = True,
    init_y: np.ndarray | None = None,
    store_log_prob: bool = True,
    n_start: int = 4096,
    max_derived_samples: int = 200_000,
) -> CloudyResult:
    """Sample the posterior of ``model`` given ``obs`` with emcee.

    ``n_steps="auto"`` runs tahr's windowed convergence controller
    (:class:`tahr.mcmc.ConvergenceConfig`; pass ``convergence`` to tune the gate);
    an integer runs a fixed chain with ``burn`` (default ``n_steps // 4``) discarded.
    Walkers start around the best of ``n_start`` Sobol points unless ``init_y`` (the
    ``last_state`` of a previous result) is given.
    """
    import emcee

    from tahr.mcmc.diagnostics import compute_diagnostics
    from tahr.mcmc.sampler import _emcee_seed, _resolve_moves, default_n_walkers

    problem = CloudyProblem(model, obs)
    n = problem.n_params
    nw = int(n_walkers or default_n_walkers(n))
    rng = np.random.default_rng(seed)

    if init_y is not None:
        p0 = np.asarray(init_y, dtype=float)
        if p0.shape != (nw, n):
            raise ValueError(f"init_y must have shape {(nw, n)}, got {p0.shape}")
        if not np.all(np.isfinite(problem.log_posterior_y(p0))):
            raise RuntimeError("init_y contains walkers with non-finite log-posterior")
    else:
        theta0 = problem.find_start(n_start, seed)
        y0 = problem.x_to_y(theta0)
        p0 = y0[None, :] + init_jitter * rng.standard_normal((nw, n))
        lp0 = problem.log_posterior_y(p0)
        for _ in range(40):
            bad = ~np.isfinite(lp0)
            if not bad.any():
                break
            p0[bad] = y0[None, :] + 0.5 * (p0[bad] - y0[None, :])
            lp0 = problem.log_posterior_y(p0)
        if not np.all(np.isfinite(lp0)):
            raise RuntimeError(f"{int((~np.isfinite(lp0)).sum())}/{nw} initial walkers have non-finite log-posterior")

    sampler = emcee.EnsembleSampler(nw, n, problem.log_posterior_y, vectorize=True, moves=_resolve_moves(moves))
    sampler.random_state = np.random.RandomState(_emcee_seed(seed)).get_state()  # reproducible from `seed`
    t0 = time.perf_counter()
    controller = None
    if n_steps == "auto":
        from tahr.mcmc.controller import ConvergenceConfig, run_windowed

        cfg = convergence or ConvergenceConfig()

        def _diag(samples_named):
            return compute_diagnostics(samples_named, accept_prob=float(np.mean(sampler.acceptance_fraction)),
                                       num_warmup=0, prior_spec=problem.prior_spec, ordering_notes=())

        chain_post, burn_stored, report = run_windowed(sampler, p0, cfg, param_names=problem.param_names,
                                                       compute_diagnostics_fn=_diag, progress=progress)
        thin = int(report["thin"])
        chain_y = np.transpose(chain_post, (1, 0, 2))
        lp = np.transpose(sampler.get_log_prob(discard=burn_stored), (1, 0)) if store_log_prob else None
        n_steps_run = int(report["true_steps"])
        burn_used = int(burn_stored * thin)
        controller = report
    else:
        n_steps_run = int(n_steps)
        burn_used = int(n_steps_run // 4 if burn is None else burn)
        sampler.run_mcmc(p0, n_steps_run, progress=progress)
        chain_y = np.transpose(sampler.get_chain(), (1, 0, 2))[:, burn_used:, :]
        lp = np.transpose(sampler.get_log_prob(), (1, 0))[:, burn_used:] if store_log_prob else None
    wall = time.perf_counter() - t0

    nw_, n_post, _ = chain_y.shape
    flat_y = chain_y.reshape(-1, n)
    flat_x = problem.y_to_x(flat_y)
    names = problem.param_names
    samples_physical = {name: flat_x[:, i].reshape(nw_, n_post) for i, name in enumerate(names)}
    samples_raw_named = {name: chain_y[:, :, i] for i, name in enumerate(names)}
    accept = float(np.mean(sampler.acceptance_fraction))
    diagnostics = compute_diagnostics(samples_physical, accept_prob=accept, num_warmup=burn_used,
                                      prior_spec=problem.prior_spec, ordering_notes=())
    diagnostics["controller"] = controller
    diagnostics["converged"] = None if controller is None else bool(controller.get("converged"))
    diagnostics["backend"] = "numpy-vectorized"

    # derived quantities and predicted columns on a (possibly thinned) chain
    thin_d = max(1, int(math.ceil(flat_x.shape[0] / max_derived_samples)))
    chain_thin = flat_x.reshape(nw_, n_post, n)[:, ::thin_d, :]
    flat_thin = chain_thin.reshape(-1, n)
    n_thin = chain_thin.shape[1]
    derived = {k: np.asarray(v).reshape(nw_, n_thin) for k, v in model.derived(flat_thin).items()}
    pred = model.predict(flat_thin)
    predicted = {f"{c}/{ion}": pred[:, k].reshape(nw_, n_thin) for k, (c, ion) in enumerate(model.keys)}

    result = CloudyResult(
        samples_physical=samples_physical,
        samples_raw=chain_y,
        samples_raw_named=samples_raw_named,
        free_param_names=tuple(names),
        free_param_bounds=tuple((float(lo), float(hi)) for lo, hi in problem.bounds),
        free_param_uses_log=tuple(False for _ in names),
        diagnostics=diagnostics,
        derived=derived,
        predicted=predicted,
        model_spec=model.to_dict(),
        obs_spec=obs.to_dict(),
        grid_meta={k: v for k, v in model.interp.grid.meta.items() if k != "example_input"},
        sampler_name="emcee",
        n_walkers=nw_,
        n_steps=n_steps_run,
        burn=burn_used,
        n_eval=int(nw_ * n_steps_run),
        wall_s=wall,
        log_prob=lp,
        derived_thin=thin_d,
    )
    result.summary = summarize(result)
    return result


def add_predicted_ions(result: CloudyResult, model: CloudModel, ions: Sequence[str], *, components: Sequence[str] | None = None) -> CloudyResult:
    """Evaluate extra ions on the saved chain and add them to ``result.predicted``/``summary``.

    ``model`` must be built on the same phases/parameters as the run (its ``param_names``
    must match) and its interpolator must carry ``ions``; the chain is thinned exactly as the
    run's derived quantities were (``result.derived_thin``), so shapes match.
    """
    if tuple(model.param_names) != tuple(result.free_param_names):
        raise ValueError(f"model parameters {model.param_names} differ from the result's {result.free_param_names}")
    comps = list(components) if components is not None else list(model.mapping)
    keys = [(c, ion) for c in comps for ion in ions]
    for c, ion in keys:
        model.interp.index_of(ion)
    thin = int(result.derived_thin)
    names = list(result.free_param_names)
    chain = np.stack([np.asarray(result.samples_physical[n])[:, ::thin] for n in names], axis=-1)
    nw, n_thin, n = chain.shape
    flat = chain.reshape(-1, n)
    full = model.expand(flat)
    cols, inside, _ = model._phase_columns(full)
    for c, ion in keys:
        j = model._species_index.get(ion, model.interp.index_of(ion))
        phs = model.mapping[c]
        if len(phs) == 1:
            pred = cols[model.phase_index[phs[0]]][:, j]
        else:
            from .derived import log_sum10

            pred = log_sum10(np.stack([cols[model.phase_index[p]][:, j] for p in phs], axis=0), axis=0)
        pred = np.where(inside, pred, np.nan).reshape(nw, n_thin)
        result.predicted[f"{c}/{ion}"] = pred
    result.summary = summarize(result)
    return result
