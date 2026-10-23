"""Evidence mode: nested sampling for model selection (component counts).

Validity domain — MEASURED on the fixed geometry (2026-08 retest,
``[private notes]``), not inherited from May:

- Nested samplers are the LOW-DIMENSION winners (12 sampled params: dynesty
  ~30 min-ESS/s with logZ, nautilus ~8) and give the evidence "for free".
- They COLLAPSE by ~20 sampled params (both eliminated at 48 with failed truth
  recovery), hence the hard warning below at ``n_sampled >= 20``. Use
  marginalized continua and per-region subproblems to stay under it.
- Cross-implementation logZ agreement (dynesty vs nautilus, both encoding
  ordering by order statistics): **0.98 nats** — the default cross-check
  tolerance is 1.0 nat. Comparing models with DIFFERENT ordered-group sizes
  requires the analytic correction: sort-encoding inflates the prior mass of
  an ordered group of size k by k!, so ``logZ_corrected = logZ - sum_g log(k_g!)``
  (reported as ``logz_ordering_correction``; both samplers here share it, so
  same-structure comparisons cancel it automatically).

The likelihood is evaluated on the sampling axis with a uniform box prior
(exactly the geometry ``mcmc_fit`` samples: log10 for N/T = Jeffreys, linear
otherwise) and ordering imposed via per-group sorting.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from .problem import build_problem

__all__ = ["nested_fit", "NestedResult", "COLLAPSE_WARN_DIM", "LOGZ_XCHECK_TOL"]

COLLAPSE_WARN_DIM = 20      # measured elimination threshold (scale48, 2026-08)
LOGZ_XCHECK_TOL = 1.0       # nats; measured dynesty-vs-nautilus spread 0.98


@dataclass(frozen=True)
class NestedResult:
    logz: float
    logz_crosscheck: float | None
    logz_ordering_correction: float     # subtract for cross-structure comparisons
    samples_x: dict                     # name -> equal-weight samples (axis space)
    n_eval: int
    n_sampled: int
    sampler: str
    wall_s: float
    notes: tuple = field(default_factory=tuple)


def _prior_transform(problem):
    lo = np.asarray(problem.lo_axis)
    hi = np.asarray(problem.hi_axis)
    groups = [np.asarray(g.indices, int) for g in problem.ordered_groups]

    def ptform(U):
        U = np.asarray(U, float)
        one = U.ndim == 1
        X = lo + np.atleast_2d(U) * (hi - lo)
        for gi in groups:
            X[:, gi] = np.sort(X[:, gi], axis=1)
        return X[0] if one else X

    return ptform


def _batched_loglike(problem):
    import jax
    import jax.numpy as jnp

    f = jax.jit(jax.vmap(problem.log_likelihood_from_x))
    return lambda X: np.asarray(f(jnp.asarray(np.atleast_2d(X))))


def nested_fit(pipeline, spectrum, windows, *, priors=None, ordering="auto",
               sample_continuum_loc=True, marginalize_continuum=None,
               continuum_prior=None, nlive=400, maxcall=2_000_000,
               cross_check=True, seed=0, dlogz=0.5) -> NestedResult:
    """Nested-sampling evidence for a pipeline (nautilus primary, dynesty check).

    Same model/prior geometry as :func:`tahr.mcmc_fit` (marginalized continuum
    recommended — it is what keeps component-count comparisons low-dimensional).
    Raises no error above :data:`COLLAPSE_WARN_DIM` sampled parameters, but
    warns loudly: the 2026-08 matrix measured recovery collapse there, so treat
    such logZ values as unreliable.

    ``maxcall`` caps likelihood evaluations for BOTH the primary (nautilus) and
    cross-check (dynesty) samplers. Above the collapse dimension a nested run
    can otherwise fail to terminate at all, so keep it finite.
    """
    from .api import _auto_velocity_ordering

    if marginalize_continuum is None:               # marginalize when present
        from ..joint import has_continuum
        marginalize_continuum = has_continuum(pipeline)
    if isinstance(ordering, str):
        if ordering != "auto":
            raise ValueError("ordering must be 'auto', None, or a list of specs")
        ordering = _auto_velocity_ordering(pipeline)
    problem = build_problem(pipeline, spectrum, windows, priors=priors,
                            ordering=ordering,
                            sample_continuum_loc=sample_continuum_loc,
                            marginalize_continuum=marginalize_continuum,
                            continuum_prior=continuum_prior)
    # _prior_transform below is a uniform box on the SAMPLING axis plus order
    # statistics — it consumes log_likelihood_from_x only, so anything carried in
    # the prior term is invisible to it. Refuse rather than silently sample the
    # wrong prior.
    if problem.derived_broadening:
        raise NotImplementedError(
            "nested_fit: PriorSpec.broadening (a derived T / b_NT prior) is not "
            "supported. The nested prior transform is a uniform box in the "
            "(b_ref, f_turb) sampling coordinates, and an inverse-CDF of the "
            "pulled-back density is not implemented. Use mcmc_fit, or state the "
            "constraint as b_ref/f_turb bounds.")
    if np.any(np.asarray(problem.prior_log) != np.asarray(problem.axis_log)):
        bad = [nm for nm, pl, al in zip(problem.param_names, problem.prior_log,
                                        problem.axis_log) if pl != al]
        raise NotImplementedError(
            f"nested_fit: a non-default PriorSpec scale= is IGNORED by the nested "
            f"prior transform (a uniform box on the sampling axis), which would "
            f"silently sample a different prior than requested for: {bad[:6]}"
            f"{'...' if len(bad) > 6 else ''}. Drop the scale override, or use "
            f"mcmc_fit, which applies it correctly.")
    n = problem.n_params
    notes: list[str] = list(problem.ordering_notes)
    if n >= COLLAPSE_WARN_DIM:
        msg = (f"nested_fit: {n} sampled parameters >= {COLLAPSE_WARN_DIM} — the "
               "2026-08 matrix measured nested-sampler recovery COLLAPSE at this "
               "scale; treat this logZ as unreliable (marginalize the continuum "
               "and/or split into per-region subproblems)")
        warnings.warn(msg)
        notes.append(msg)

    ord_corr = 0.0
    for g in problem.ordered_groups:
        ord_corr += math.lgamma(len(g.indices) + 1)
    if ord_corr:
        notes.append(f"ordering via sort: logZ includes +{ord_corr:.3f} nats of "
                     "ordered-group prior inflation (logz_ordering_correction)")

    ptform = _prior_transform(problem)
    loglike = _batched_loglike(problem)

    t0 = time.perf_counter()
    from nautilus import Sampler
    ns = Sampler(ptform, lambda X: loglike(X), n_dim=n, n_live=nlive,
                 vectorized=True, pass_dict=False, seed=seed)
    # `maxcall` must bind the PRIMARY sampler too — nautilus defaults to
    # n_like_max=inf, so without this a run above COLLAPSE_WARN_DIM (where the
    # posterior is unlearnable) never returns, and the budget silently applied
    # only to the dynesty cross-check.
    ns.run(verbose=False, discard_exploration=True, n_like_max=maxcall)
    pts, log_w, _ = ns.posterior()
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    idx = np.random.default_rng(seed).choice(len(pts),
                                             size=min(4000, len(pts)), p=w)
    samples_x = {nm: pts[idx][:, i] for i, nm in enumerate(problem.param_names)}
    logz = float(ns.log_z)
    n_eval = int(ns.n_like)

    logz_xc = None
    if cross_check:
        import dynesty
        dns = dynesty.NestedSampler(
            lambda x: float(loglike(x)[0]), ptform, n, nlive=nlive,
            rstate=np.random.default_rng(seed + 1))
        dns.run_nested(maxcall=maxcall, print_progress=False, dlogz=dlogz)
        logz_xc = float(dns.results.logz[-1])
        n_eval += int(dns.results.ncall.sum())
        if abs(logz_xc - logz) > LOGZ_XCHECK_TOL:
            msg = (f"nested_fit: cross-check disagreement |Δ logZ| = "
                   f"{abs(logz_xc - logz):.2f} > {LOGZ_XCHECK_TOL} nats "
                   f"(nautilus {logz:.2f} vs dynesty {logz_xc:.2f}) — do not "
                   "trust this evidence without investigation")
            warnings.warn(msg)
            notes.append(msg)

    return NestedResult(
        logz=logz, logz_crosscheck=logz_xc, logz_ordering_correction=ord_corr,
        samples_x=samples_x, n_eval=n_eval, n_sampled=n,
        sampler="nautilus(+dynesty)" if cross_check else "nautilus",
        wall_s=time.perf_counter() - t0, notes=tuple(notes))
