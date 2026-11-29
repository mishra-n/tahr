"""Profile-likelihood bounds from a sampled chain.

A marginal credible interval is the posterior **projected** onto one axis, so it carries two
things that are not statements about the parameter itself: the prior on the nuisance
parameters, and the **volume** of nuisance space compatible with each value. When a parameter
is only reachable in a thin sliver of the nuisance space, the marginal is suppressed there by
geometry alone and reads as a constraint the data never imposed.

A measured example of the effect: a hidden H I component in a real multi-component fit had
a marginal 68% upper limit of log N = 14.5, while the likelihood was flat out to 17.7. High
column required b < ~20 km/s, which occupies ~3% of a uniform b prior on (2, 100), so the
marginal was down-weighted ~0.75 dex by volume. Seeded least-squares fits confirmed the
direction was flat (chi2 spanned 0.52 over 3430 pixels across columns 13.2-14.5).

The **profile** answers the other question -- at each value of the parameter of interest, the
best achievable likelihood over all others -- and is free of both effects.

Two estimators live here:

* :func:`profile_1d` -- the **chain-based** profile: bin the draws and take the maximum
  log-likelihood per bin. Cheap, covers every parameter at once, and **biased low**: it can
  only see what the chain visited, so it is a LOWER BOUND on the true profile and its bounds
  are conservative (too tight, never too loose). :func:`profile_1d` quantifies that bias
  itself by recomputing from half the draws -- the profile analogue of R-hat.
* :func:`profile_exact` -- the **true** profile: fix the parameter and re-optimize every other
  one. Exact, but one optimization per grid point, so it is for named parameters rather than
  a full sweep. It warm-starts from the chain, which is what makes it affordable.

Note on what counts as a nuisance parameter here: with ``marginalize_continuum=True`` the
continuum coefficients are already integrated out **analytically and exactly**
(:mod:`tahr.linear_marginal`). So the split is marginalize-the-linear, profile-the-nonlinear,
which is the statistically appropriate treatment of each.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DELTA_LNL",
    "ProfileResult",
    "d_eff_from_loglik",
    "maxbin_bias",
    "maxbin_noise",
    "profile_1d",
    "profile_all",
    "ExactProfileResult",
    "profile_exact",
    "seeds_from_chain",
    "SumProfileResult",
    "profile_sum",
    "sum_indices",
    "total_log10",
    "support_indicator",
]

# Wilks thresholds on Delta(log L) for a ONE-parameter profile, i.e. chi2.ppf(p, 1) / 2.
#
# The one-sided entry is not a rounding of the two-sided one and the distinction matters:
# a parameter that is unbounded below -- an upper limit on something undetected -- uses the
# one-sided threshold. Quoting the two-sided 1.921 for a one-sided limit inflates it.
DELTA_LNL = {
    "68": 0.5,        # 68.27% two-sided, Delta chi2 = 1
    "95": 1.9207,     # 95% two-sided,    Delta chi2 = 3.841
    "95_upper": 1.3528,   # 95% ONE-SIDED,    Delta chi2 = 2.706
    "99": 3.3174,     # 99% two-sided,    Delta chi2 = 6.635
}
"""Drop in log-likelihood from the profile maximum for each named confidence level (``"68"``,
``"95"``, ``"99"`` two-sided; ``"95_upper"`` one-sided, for limits)."""


@dataclass(frozen=True)
class ProfileResult:
    """One parameter's chain-based profile.

    ``peak_loglik`` is the maximum log-likelihood among draws falling in each bin, so the
    curve is an envelope of the scatter rather than a fit to it.
    """

    name: str
    centres: np.ndarray        # (n_bins,) bin centres, in the parameter's own units
    peak_loglik: np.ndarray    # (n_bins,) max log L per bin
    counts: np.ndarray         # (n_bins,) draws per bin
    best: float                # parameter value at the overall maximum
    max_loglik: float
    # Peak log-likelihood from HALF the draws, on the SAME bin edges (NaN where that bin
    # held too few). Comparing envelopes directly -- rather than the bounds they imply --
    # is what makes the convergence check sensitive: bounds are quantized to bin centres,
    # so a real rise in the envelope smaller than one bin width does not move them at all.
    half_peak: np.ndarray | None = None
    # Measured nuisance dimension and the resulting per-bin bias/noise at the MEDIAN bin
    # occupancy. These decide whether any of the above means anything.
    d_eff: float = float("nan")
    bias: float = float("nan")
    noise: float = float("nan")

    def reliable(self, level: str = "68", *, max_noise_frac: float = 0.3) -> bool:
        """Is the chain-based profile usable at all for this parameter?

        False when the per-bin maximum is displaced or scattered by an appreciable fraction
        of the threshold being tested -- which at tahr's typical 24-85 sampled parameters is
        the normal case, not an edge case. When this is False the bounds are not merely
        conservative, they are degenerate: a perfectly converged 400 000-draw Gaussian chain
        at d = 25 returns a 68% interval collapsed to a single bin.

        Use :func:`profile_exact` instead when this is False.
        """
        d = DELTA_LNL[level]
        if not np.isfinite(self.noise) or not np.isfinite(self.bias):
            return False
        # The BIAS largely cancels between bins of equal occupancy; the NOISE does not, and
        # the differential bias between a dense peak bin and a sparse tail bin does not.
        return bool(self.noise < max_noise_frac * d and self.bias < 2.0 * d)

    def bounds(self, level: str = "68") -> tuple[float, float]:
        """Where the profile falls ``DELTA_LNL[level]`` below its maximum.

        Returns ``-inf`` / ``+inf`` on a side where the profile never drops that far within
        the sampled range -- i.e. the data does not bound the parameter on that side, which
        is a result, not a failure.
        """
        return _bounds(self.centres, self.peak_loglik, DELTA_LNL[level])

    def converged(self, level: str = "68", tol: float = 0.25) -> bool:
        """Has the per-bin maximum converged?

        Compares the envelope from half the draws against the full one. Doubling the draws
        can only RAISE a per-bin maximum, so the median rise is a direct estimate of how far
        the current envelope still sits below the true profile. If that rise is an
        appreciable fraction of the threshold being used, the bounds are still moving and the
        result should be read as a lower bound on the true profile.

        Deliberately NOT a comparison of the implied bounds: those are quantized to bin
        centres, so they can be identical while the envelope underneath has shifted by most
        of a threshold.
        """
        if self.half_peak is None:
            return False
        both = np.isfinite(self.half_peak) & np.isfinite(self.peak_loglik)
        if both.sum() < 3:
            return False
        rise = float(np.median(self.peak_loglik[both] - self.half_peak[both]))
        return bool(rise <= tol * DELTA_LNL[level])

    def envelope_rise(self, ) -> float:
        """Median rise in the envelope from half the draws to all of them (diagnostic)."""
        if self.half_peak is None:
            return float("nan")
        both = np.isfinite(self.half_peak) & np.isfinite(self.peak_loglik)
        if both.sum() < 3:
            return float("nan")
        return float(np.median(self.peak_loglik[both] - self.half_peak[both]))


def d_eff_from_loglik(loglik) -> float:
    """Effective nuisance dimension, measured as ``2 * Var(log L)``.

    For draws from a posterior near a quadratic maximum, ``profile - logL`` is
    ``Gamma(d/2, 1)`` with variance ``d/2``, so twice the variance of log L recovers the
    dimension with no theory input. Verified against synthetic Gaussians: D = 4, 12, 25, 50,
    85 recover as 4.01, 11.99, 25.14, 49.92, 84.83.

    This is the number that decides whether a chain-based profile means anything.
    """
    L = np.asarray(loglik, float).reshape(-1)
    L = L[np.isfinite(L)]
    return float(2.0 * np.var(L)) if L.size > 2 else float("nan")


def maxbin_bias(d_eff: float, n: int) -> float:
    """How far below the true profile a bin's maximum sits, in nats.

    ``max_i logL = profile - min_i D_i`` with ``D_i ~ Gamma(d/2, 1)``, so the bias is
    ``E[min of n draws from Gamma(d/2,1)] = \int (1 - F(x))^n dx``.

    **This is the function that condemns the chain-based estimator at tahr's dimension.**
    Thresholds are 0.5 / 1.35 / 1.92 nats, and measured values are:

    ======  ======  ======  =======  ========
    d       n=30    n=300   n=5000   n=50000
    ======  ======  ======  =======  ========
    4        0.25    0.07     0.02     0.01
    16       3.39    2.24     1.44     1.03
    25       6.44    4.73     3.43     2.71
    85      30.34   26.19    22.61    20.34
    ======  ======  ======  =======  ========

    At d = 25 even a 50 000-draw bin is displaced by more than the whole 95% threshold, and
    a 400 000-draw Gaussian chain returns a 68% interval collapsed to a single bin. The
    failure is in NUISANCE DIMENSION, not draw count, so more sampling does not fix it.
    """
    if not np.isfinite(d_eff) or d_eff <= 0 or n < 1:
        return float("nan")
    from scipy.integrate import quad
    from scipy.stats import gamma
    try:
        return float(quad(lambda x: (1.0 - gamma.cdf(x, d_eff / 2.0)) ** n,
                          0.0, np.inf, limit=200)[0])
    except Exception:
        return float("nan")


def maxbin_noise(d_eff: float, n: int, *, n_mc: int = 20000, seed: int = 0) -> float:
    """Irreducible scatter of a bin maximum: ``std[min of n Gamma(d/2,1)]``.

    No bias correction removes this; it is what makes an outermost-crossing rule fragile in
    sparse tail bins.
    """
    if not np.isfinite(d_eff) or d_eff <= 0 or n < 1:
        return float("nan")
    rng = np.random.default_rng(seed)
    g = rng.gamma(d_eff / 2.0, 1.0, size=(n_mc, min(int(n), 4000)))
    return float(np.std(g.min(axis=1)))



def _seed_rows(seed_x, k):
    """Finite seed rows for grid point ``k``; accepts (K, n) or (K, J, n)."""
    if seed_x is None:
        return []
    a = np.asarray(seed_x, float)
    rows = a[k][None, :] if a.ndim == 2 else a[k]
    return [r for r in rows if np.all(np.isfinite(r))]


def _bounds(centres, peaks, delta):
    """Outermost bin centres whose peak is within ``delta`` of the maximum."""
    if len(centres) == 0:
        return float("nan"), float("nan")
    top = float(np.max(peaks))
    ok = peaks >= top - delta
    if not ok.any():
        return float("nan"), float("nan")
    lo_i = int(np.argmax(ok))
    hi_i = len(ok) - 1 - int(np.argmax(ok[::-1]))
    # Touching the edge of the sampled range means the profile never came back down there,
    # so the parameter is unbounded on that side as far as this chain can tell.
    lo = -np.inf if lo_i == 0 else float(centres[lo_i])
    hi = np.inf if hi_i == len(centres) - 1 else float(centres[hi_i])
    return lo, hi


def _profile_curve(values, loglik, *, edges, min_count):
    """Per-bin max on FIXED edges. Returns full-length arrays with NaN in empty bins."""
    nbins = len(edges) - 1
    idx = np.clip(np.digitize(values, edges) - 1, 0, nbins - 1)
    p = np.full(nbins, np.nan)
    n = np.zeros(nbins, dtype=int)
    for k in range(nbins):
        m = idx == k
        cnt = int(m.sum())
        n[k] = cnt
        if cnt >= min_count:
            p[k] = float(np.max(loglik[m]))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, p, n


def profile_1d(values, loglik, *, name: str = "", nbins: int = 40, min_count: int = 5,
               range_pct: tuple[float, float] = (0.05, 99.95)) -> ProfileResult | None:
    """Chain-based profile of ``loglik`` against ``values``.

    Both arrays are flattened and must correspond draw-for-draw. Non-finite log-likelihoods
    are dropped. Returns ``None`` when fewer than three bins survive ``min_count``, which is
    the honest outcome for a parameter the chain barely explored.
    """
    v = np.asarray(values, float).reshape(-1)
    L = np.asarray(loglik, float).reshape(-1)
    if v.shape != L.shape:
        raise ValueError(f"values {v.shape} and loglik {L.shape} must have the same size; "
                         "they must correspond draw-for-draw")
    good = np.isfinite(L) & np.isfinite(v)
    v, L = v[good], L[good]
    if v.size < 3 * min_count:
        return None

    lo, hi = np.percentile(v, list(range_pct))
    if not np.isfinite(lo) or hi <= lo:
        return None

    edges = np.linspace(lo, hi, nbins + 1)
    centres, p_all, n_all = _profile_curve(v, L, edges=edges, min_count=min_count)
    keep = np.isfinite(p_all)
    if keep.sum() < 3:
        return None

    # Half-sample envelope on the SAME edges. Take every other draw rather than the first
    # half: a chain's halves are not exchangeable when mixing is imperfect, and that would
    # confound drift with the sampling bias this is meant to isolate.
    _, p_half_all, _ = _profile_curve(v[::2], L[::2], edges=edges,
                                      min_count=max(1, min_count // 2))

    c, p, n = centres[keep], p_all[keep], n_all[keep]
    ph = p_half_all[keep]

    d_eff = d_eff_from_loglik(L)
    n_med = int(np.median(n)) if len(n) else 0
    bias = maxbin_bias(d_eff, max(n_med, 1))
    noise = maxbin_noise(d_eff, max(n_med, 1))

    return ProfileResult(name=name, centres=c, peak_loglik=p, counts=n,
                         best=float(c[int(np.argmax(p))]), max_loglik=float(np.max(p)),
                         half_peak=ph, d_eff=d_eff, bias=bias, noise=noise)


def profile_all(samples: dict, loglik, *, names=None, **kw) -> dict:
    """:func:`profile_1d` over a ``{name: (n_walkers, n_draws)}`` mapping."""
    L = np.asarray(loglik, float).reshape(-1)
    out = {}
    for nm in (names or list(samples)):
        if nm not in samples:
            continue
        r = profile_1d(samples[nm], L, name=nm, **kw)
        if r is not None:
            out[nm] = r
    return out


@dataclass(frozen=True)
class ExactProfileResult:
    """A true (re-optimized) profile, with the diagnostics needed to trust it."""

    name: str
    grid: np.ndarray            # (K,) fixed values of the parameter
    loglik: np.ndarray          # (K,) profile; NaN where infeasible or the optimizer failed
    x_opt: np.ndarray           # (K, n) argmax on the sampled axis
    start_spread: np.ndarray    # (K,) best - worst across starts; > ~0.5 means not converged
    status: tuple

    def bounds(self, level: str = "68") -> tuple[float, float]:
        """Outermost grid values whose profile is within ``DELTA_LNL[level]`` of the
        maximum; ``-inf`` / ``inf`` where that reaches the end of the grid (unbounded
        there as far as the grid shows), NaN with fewer than 3 finite points."""
        ok = np.isfinite(self.loglik)
        if ok.sum() < 3:
            return float("nan"), float("nan")
        return _bounds(self.grid[ok], self.loglik[ok], DELTA_LNL[level])

    def multistart_ok(self, level: str = "68", tol: float = 0.5) -> bool:
        """True if, at every grid point, the starts agree to within ``tol`` nats (best
        minus worst). ``level`` is not used."""
        sp = self.start_spread[np.isfinite(self.start_spread)]
        return bool(sp.size and np.nanmax(sp) <= tol)

    def n_failed(self) -> int:
        """Grid points whose status is neither ``"ok"`` nor ``"infeasible"``."""
        return int(sum(1 for st in self.status if st not in ("ok", "infeasible")))


def profile_exact(problem, index: int, grid, *, seed_x=None, chain_floor=None,
                  maxiter: int = 400, include_support: bool = True, ladder: bool = True,
                  freeze=None, verbose: bool = False) -> ExactProfileResult:
    """TRUE profile: fix parameter ``index`` at each grid value, re-optimize all the others.

    This is the product; :func:`profile_1d` is only a screen. Unlike the chain-based
    estimator this does not degrade with nuisance dimension, which is why it is the only
    usable option for a fit with 24-85 sampled parameters.

    Optimizes in **x** (the sampled axis), where the constraints are natural and
    ``log_likelihood_from_x`` is ordering-agnostic. Keeps the ``DerivedBroadeningPrior``
    HARD support -- that (T, b_NT) rectangle is physical, and profiling the bare likelihood
    lets the optimizer escape into unphysical ``f_turb -> 0`` and inflates every bound.

    Three things make the result trustworthy, all learned the hard way from a run whose
    profile came back NARROWER than the marginal (impossible for a correct profile --
    maximizing over nuisance parameters can only flatten the curve, so a too-sharp profile
    means the optimizer stalled away from its seed):

    * **continuation ladder** -- solve outward from the peak, seeding each point from the
      previous converged solution, resetting at the turn so no seed crosses the peak. The
      chain covers far less of the grid than the grid needs, so cold starts fail in the tails.
    * **multi-start** -- ladder + chain seed + ``x_init``; keep the best, report the spread.
      A point whose starts disagree by more than ~0.5 nats is not converged.
    * **chain-envelope floor** (``chain_floor``) -- the best chain draw at each grid point is
      a LOWER BOUND on the profile by construction, so any point falling below it is a failed
      optimization, flagged rather than reported.

    Ordering is not imposed: unordered profiling answers "can ANY component carry this
    value", which is the question a hidden-component limit asks.
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    terms = tuple(getattr(problem, "derived_broadening", ()) or ())
    use_support = bool(include_support and terms)

    n = int(problem.n_params)
    lo = np.asarray(problem.lo_axis, float)
    hi = np.asarray(problem.hi_axis, float)
    frozen = set(int(i) for i in (freeze if freeze is not None else ()))
    free = [i for i in range(n) if i != index and i not in frozen]
    held = np.array(sorted(frozen), int)
    bnds = list(zip(lo[free], hi[free]))
    free_arr = np.asarray(free, int)
    g = np.asarray(grid, float)
    K = len(g)

    @jax.jit
    def _neg(z, xv, xheld):
        x = jnp.zeros(n).at[jnp.asarray(free_arr)].set(z).at[index].set(xv)
        if len(held):
            x = x.at[jnp.asarray(held)].set(xheld)
        ll = problem.log_likelihood_from_x(x)
        if use_support:
            ll = ll + support_indicator(terms, x, jnp)
        return -ll

    vg = jax.jit(jax.value_and_grad(_neg))

    def run(z0, xv, xheld):
        z0 = np.clip(np.asarray(z0, float), lo[free], hi[free])
        r = minimize(lambda z: (lambda v, gr: (float(v), np.asarray(gr, float)))(
                         *vg(jnp.asarray(z), xv, jnp.asarray(xheld))),
                     z0, jac=True, method="L-BFGS-B", bounds=bnds,
                     options={"maxiter": int(maxiter)})
        return -float(r.fun), np.asarray(r.x, float)

    x_init = np.asarray(problem.x_init, float)
    out = np.full(K, np.nan)
    xo = np.full((K, n), np.nan)
    spread = np.full(K, np.nan)
    status = ["ok"] * K

    # Order the sweep outward from the grid point with the best seed, so the ladder never
    # has to climb: start where the chain is densest and walk downhill in both directions.
    if seed_x is not None and np.any(np.all(np.isfinite(seed_x), axis=1)):
        ok_seed = np.where(np.all(np.isfinite(seed_x), axis=1))[0]
        k0 = int(ok_seed[len(ok_seed) // 2])
    else:
        k0 = K // 2
    order = list(range(k0, K)) + list(range(k0 - 1, -1, -1))

    prev = None
    for step, k in enumerate(order):
        xv = float(g[k])
        if not (lo[index] <= xv <= hi[index]):
            # do NOT clip: a clipped point returns a duplicate boundary value that reads as
            # a flat unbounded top. Missing data is the honest answer.
            status[k] = "infeasible"
            continue
        if step == len(range(k0, K)):
            prev = None                      # turn: never seed across the peak
        cand = _seed_rows(seed_x, k)
        src = cand[0] if len(cand) else x_init
        xheld = src[held] if len(held) else np.zeros(0)
        starts = []
        if prev is not None:
            starts.append(prev)
        for c in cand:
            starts.append(c[free_arr])
        starts.append(x_init[free_arr])
        vals = []
        for z0 in starts:
            try:
                vals.append(run(z0, xv, xheld))
            except Exception as exc:
                status[k] = f"error:{type(exc).__name__}"
        if not vals:
            status[k] = status[k] if status[k] != "ok" else "all-starts-failed"
            continue
        best_i = int(np.argmax([v for v, _ in vals]))
        out[k] = vals[best_i][0]
        zb = vals[best_i][1]
        xk = np.zeros(n); xk[free_arr] = zb; xk[index] = xv
        if len(held):
            xk[held] = xheld
        xo[k] = xk
        spread[k] = float(max(v for v, _ in vals) - min(v for v, _ in vals))
        prev = zb
        if chain_floor is not None and np.isfinite(chain_floor[k]) and \
                out[k] < chain_floor[k] - 1e-6:
            # the chain reached a better point than the optimizer did: it failed here
            status[k] = "below-chain-floor"
        if verbose:
            print(f"  {k + 1}/{K} x={xv:.3f} logL={out[k]:.3f} spread={spread[k]:.3f} "
                  f"{status[k]}", flush=True)
    return ExactProfileResult(name=str(getattr(problem, "param_names", [""] * n)[index]),
                              grid=g, loglik=out, x_opt=xo, start_spread=spread,
                              status=tuple(status))


def seeds_from_chain(values, loglik, x_all, grid, k: int = 1):
    """Top-``k`` chain draws near each grid point, as warm starts for :func:`profile_exact`.

    Returns ``(n_grid, n_params)`` for ``k == 1`` and ``(n_grid, k, n_params)`` otherwise.

    Why ``k > 1`` matters: the exact profile's failure mode on a real problem is
    MULTIMODALITY, not slow convergence -- a single start converges fine but to whichever
    basin it began in, giving a profile that is the lower envelope of the basins rather than
    the upper one. The chain has already explored those basins, so the cheapest global
    search available is to start from several of its best draws in each bin. Taking the
    top-k by log L rather than k at random biases the starts toward the competitive modes.
    """
    v = np.asarray(values, float).reshape(-1)
    L = np.asarray(loglik, float).reshape(-1)
    X = np.asarray(x_all, float).reshape(len(v), -1)
    g = np.asarray(grid, float)
    edges = np.concatenate([[-np.inf], 0.5 * (g[1:] + g[:-1]), [np.inf]])
    idx = np.clip(np.digitize(v, edges) - 1, 0, len(g) - 1)
    if k <= 1:
        seeds = np.full((len(g), X.shape[1]), np.nan)
        for j in range(len(g)):
            m = (idx == j) & np.isfinite(L)
            if m.any():
                seeds[j] = X[m][int(np.argmax(L[m]))]
        return seeds
    seeds = np.full((len(g), k, X.shape[1]), np.nan)
    for j in range(len(g)):
        m = np.flatnonzero((idx == j) & np.isfinite(L))
        if m.size:
            order = m[np.argsort(-L[m])][:k]
            seeds[j, :len(order)] = X[order]
    return seeds


_LN10 = float(np.log(10.0))


def sum_indices(problem, suffix: str = "_N_HI"):
    """Sampled-axis indices whose names end in ``suffix``, checked to be log-axis columns."""
    names = list(problem.param_names)
    idx = [i for i, nm in enumerate(names) if nm.endswith(suffix)]
    if not idx:
        raise ValueError(f"no sampled parameter ends in {suffix!r}")
    axis_log = np.asarray(problem.axis_log, bool)
    bad = [names[i] for i in idx if not axis_log[i]]
    if bad:
        raise ValueError(f"{bad} are not log-axis parameters; 10**x is not a column for them")
    return np.asarray(idx, int)


def total_log10(x, idx):
    """``log10(sum_i 10**x_i)`` over ``idx``, computed stably via logsumexp."""
    from scipy.special import logsumexp
    a = np.asarray(x, float)[..., np.asarray(idx, int)]
    return logsumexp(a * _LN10, axis=-1) / _LN10


@dataclass(frozen=True)
class SumProfileResult:
    """Profile of a derived SUM of columns (e.g. total N(H I))."""

    names: tuple
    grid: np.ndarray
    loglik: np.ndarray
    x_opt: np.ndarray
    t_achieved: np.ndarray      # realized total: the always-on constraint check
    start_spread: np.ndarray
    status: tuple

    def bounds(self, level: str = "68"):
        """Interval in the summed log10 column; same rule as
        :meth:`ExactProfileResult.bounds`."""
        ok = np.isfinite(self.loglik)
        if ok.sum() < 3:
            return float("nan"), float("nan")
        return _bounds(self.grid[ok], self.loglik[ok], DELTA_LNL[level])

    def constraint_error(self) -> float:
        """Largest ``|t_achieved - grid|`` (dex) over grid points with a result: how
        well the optimizer held the sum at its fixed value."""
        ok = np.isfinite(self.t_achieved)
        return float(np.max(np.abs(self.t_achieved[ok] - self.grid[ok]))) if ok.any() else np.nan

    def multistart_ok(self, tol: float = 0.5) -> bool:
        """True if, at every grid point, the starts agree to within ``tol`` nats."""
        sp = self.start_spread[np.isfinite(self.start_spread)]
        return bool(sp.size and np.nanmax(sp) <= tol)

    def n_failed(self) -> int:
        """Grid points whose status is neither ``"ok"`` nor ``"infeasible"``."""
        return int(sum(1 for s in self.status if s not in ("ok", "infeasible")))


def profile_sum(problem, indices, grid, *, seed_x=None, chain_floor=None, maxiter: int = 400,
                include_support: bool = True, edge_pad: float = 1e-6, freeze=None,
                subspace=None, x_ref=None, verbose: bool = False):
    """Profile a derived SUM of log-columns: ``T = log10(sum_i 10**x_i)``.

    The science quantity for a multi-component absorber is the total column, which is a
    nonlinear function of several parameters rather than a coordinate -- so
    :func:`profile_exact` cannot reach it.

    **Method: floor-shifted softmax over the summed block.** With ``w_min_i = 10**(lo_i - T)``
    and ``c = 1 - sum w_min``::

        w = w_min + c * softmax(z),    x_i = T + log10(w_i)

    The constraint ``sum 10**x_i = 10**T`` then holds to ~1e-16 dex BY CONSTRUCTION, and both
    box edges are exact. The naive softmax (``x_i = T + log10(softmax(z)_i)``) must not be
    used: it is shift-invariant, so gauge-fixing it to a box either admits ``x_i`` up to
    ``log10(m)`` below ``lo_i`` or excludes feasible points -- the latter silently returning a
    profile that is too LOW, i.e. a spuriously tight bound.

    Gauge-fixing ``z_0 = 0`` removes the flat direction, leaving ``n-1`` free parameters --
    the same as :func:`profile_exact`. So profiling a derived sum costs no more than
    profiling one coordinate.

    **Wilks stays chi2_1**: the total is ONE scalar function of the parameters, however many
    components are summed. It is not m degrees of freedom.
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    if jnp.zeros(1).dtype != jnp.float64:
        raise RuntimeError(
            "profile_sum needs float64 (tahr/__init__.py enables jax_enable_x64). In float32 "
            "10**17 carries ~1e10 absolute precision and the weak components vanish from the "
            "sum entirely, silently zeroing their gradients.")

    S = np.asarray(indices, int)
    m = len(S)
    n = int(problem.n_params)
    frozen = set(int(i) for i in (freeze if freeze is not None else ()))
    U = np.array([i for i in range(n) if i not in set(S.tolist()) and i not in frozen], int)
    held = np.array(sorted(frozen), int)
    lo = np.asarray(problem.lo_axis, float)
    hi = np.asarray(problem.hi_axis, float)
    lo_S = lo[S] + edge_pad * (hi[S] - lo[S])

    t_floor = float(total_log10(lo_S, np.arange(m)))
    t_ceil = float(np.min(hi[S]))

    ordered = {i for g in (getattr(problem, "ordered_groups", ()) or ()) for i in g.indices}
    clash = sorted(set(S.tolist()) & ordered)
    if clash:
        import warnings
        warnings.warn(f"summed indices {clash} lie in an ordered group; the optimum may "
                      "violate that ordering, making this an UPPER bound on the ordered "
                      "profile. The sum is permutation-symmetric but the likelihood is not.")

    terms = tuple(getattr(problem, "derived_broadening", ()) or ())
    use_support = bool(include_support and terms)

    # Optional PCA subspace for the nuisance block. On a degenerate manifold most of the
    # free directions are flat, and L-BFGS-B in 78 dimensions wanders rather than converging
    # (measured: 1625-nat spread between starts). The chain has already found which
    # directions carry curvature, so optimizing `u = u_ref + B @ c` with B the leading
    # principal components reduces the search to ~20 dimensions. If the true optimum lies
    # outside the span the result is a LOWER bound -- conservative, and statable.
    B = None if subspace is None else np.asarray(subspace, float)   # (len(U), k)
    u_ref = (np.asarray(problem.x_init, float) if x_ref is None
             else np.asarray(x_ref, float))[U]
    n_free_u = len(U) if B is None else B.shape[1]
    lo_S_j, S_j, U_j = jnp.asarray(lo_S), jnp.asarray(S), jnp.asarray(U)
    B_j = None if B is None else jnp.asarray(B)
    u_ref_j = jnp.asarray(u_ref)

    held_j = jnp.asarray(held) if len(held) else None

    def _x_from_q(q, t, xheld):
        z = jnp.concatenate([jnp.zeros((1,), q.dtype), q[:m - 1]])     # gauge z_0 = 0
        log_wmin = _LN10 * (lo_S_j - t)
        log_c = jnp.log1p(-jnp.exp(jax.scipy.special.logsumexp(log_wmin)))
        log_w = jnp.logaddexp(log_wmin, log_c + jax.nn.log_softmax(z))
        x_S = t + log_w / _LN10
        u = (q[m - 1:] if B_j is None
             else jnp.clip(u_ref_j + B_j @ q[m - 1:], jnp.asarray(lo[U]), jnp.asarray(hi[U])))
        x = jnp.zeros((n,), q.dtype).at[U_j].set(u).at[S_j].set(x_S)
        if held_j is not None:
            x = x.at[held_j].set(xheld)
        return x

    @jax.jit
    def _neg(q, t, xheld):
        x = _x_from_q(q, t, xheld)
        ll = problem.log_likelihood_from_x(x)
        if use_support:
            ll = ll + support_indicator(terms, x, jnp)
        return -ll

    vg = jax.jit(jax.value_and_grad(_neg))
    x_of = jax.jit(_x_from_q)

    BIG = 200.0
    bnds = ([(-BIG, BIG)] * (m - 1)
            + (list(zip(lo[U], hi[U])) if B is None else [(-BIG, BIG)] * n_free_u))

    def q_of_x(x):
        x = np.asarray(x, float)
        z = _LN10 * (x[S] - x[S[0]])
        u = (np.clip(x[U], lo[U], hi[U]) if B is None
             else B.T @ (x[U] - u_ref))            # least-squares coords (B orthonormal)
        return np.concatenate([np.clip(z[1:], -BIG, BIG), u])

    g = np.asarray(grid, float)
    K = len(g)
    out = np.full(K, np.nan)
    xo = np.full((K, n), np.nan)
    tach = np.full(K, np.nan)
    spread = np.full(K, np.nan)
    status = ["ok"] * K
    q_init = q_of_x(np.asarray(problem.x_init, float))

    feasible = np.where((g > t_floor) & (g <= t_ceil))[0]
    if len(feasible) == 0:
        raise ValueError(f"no grid point inside the feasible band ({t_floor:.3f}, {t_ceil:.3f}]")
    k0 = int(feasible[len(feasible) // 2])
    order = list(range(k0, K)) + list(range(k0 - 1, -1, -1))

    prev = None
    for step, k in enumerate(order):
        t = float(g[k])
        if not (t_floor < t <= t_ceil):
            status[k] = "infeasible"
            continue
        if step == len(range(k0, K)):
            prev = None                          # turn: never seed across the peak
        cand = _seed_rows(seed_x, k)
        src = cand[0] if len(cand) else np.asarray(problem.x_init, float)
        xheld = src[held] if len(held) else np.zeros(0)
        starts = ([prev] if prev is not None else [])
        for c in cand:
            starts.append(q_of_x(c))
        starts.append(q_init)
        vals = []
        for q0 in starts:
            try:
                q0 = np.clip(np.asarray(q0, float), [b[0] for b in bnds], [b[1] for b in bnds])
                r = minimize(lambda q: (lambda v, gr: (float(v), np.asarray(gr, float)))(
                                 *vg(jnp.asarray(q), t, jnp.asarray(xheld))),
                             q0, jac=True, method="L-BFGS-B", bounds=bnds,
                             options={"maxiter": int(maxiter)})
                vals.append((-float(r.fun), np.asarray(r.x, float)))
            except Exception as exc:
                status[k] = f"error:{type(exc).__name__}"
        if not vals:
            status[k] = status[k] if status[k] != "ok" else "all-starts-failed"
            continue
        bi = int(np.argmax([v for v, _ in vals]))
        out[k] = vals[bi][0]
        qb = vals[bi][1]
        xb = np.asarray(x_of(jnp.asarray(qb), t, jnp.asarray(xheld)), float)
        xo[k] = xb
        tach[k] = float(total_log10(xb, S))
        spread[k] = float(max(v for v, _ in vals) - min(v for v, _ in vals))
        prev = qb
        if chain_floor is not None and np.isfinite(chain_floor[k]) and \
                out[k] < chain_floor[k] - 1e-6:
            status[k] = "below-chain-floor"
        if verbose:
            print(f"  {k + 1}/{K} T={t:.3f} logL={out[k]:.3f} dT={tach[k] - t:+.2e} "
                  f"spread={spread[k]:.3f} {status[k]}", flush=True)

    return SumProfileResult(
        names=tuple(problem.param_names[i] for i in S), grid=g, loglik=out, x_opt=xo,
        t_achieved=tach, start_spread=spread, status=tuple(status))


def support_indicator(terms, x, xp):
    """0 inside every derived (T, b_NT) rectangle, ``-inf`` outside.

    **Not** :func:`~tahr.fastlike.broadening_prior.derived_log_prior`. That returns a log
    DENSITY -- ``log_norm + 2 log b_ref - 0.5 log f_turb - log T - log b_NT``, Jacobian
    included -- so adding it profiles ``likelihood x prior`` rather than the likelihood, and
    its shape term actively pulls the optimizer (the ``-0.5 log f_turb`` piece rewards
    driving f_turb down). It also makes the returned value incomparable with a log-likelihood
    computed anywhere else, which is how this was caught: every grid point of a real run came
    out below the chain's own best draw, flagged by ``chain_floor``.

    What the profile needs is the rectangle as a HARD CONSTRAINT and nothing else, so that
    inside the support the objective is exactly the likelihood.
    """
    from ..fastlike.broadening_prior import to_physical
    total = 0.0
    for t in terms:
        T, b_NT = to_physical(t, x[t.i_b_ref], x[t.i_f_turb], xp)
        inside = ((T >= t.T_lo) & (T <= t.T_hi)
                  & (b_NT >= t.bNT_lo) & (b_NT <= t.bNT_hi))
        total = total + xp.where(inside, 0.0, -xp.inf)
    return total
