"""Observed ionic column densities and the likelihood terms they define.

Each (component, ion) observation is one of

* :class:`Detection` -- log N with asymmetric 1-sigma errors (dex);
* :class:`UpperLimit` / :class:`LowerLimit` -- soft one-sided limits,
  ``log Phi((lim - model)/sigma)``;
* :class:`Range` -- a flat box ``[lo, hi]`` with soft Gaussian edges, for a column the data
  bracket but do not measure (saturated H I: AOD lower limit, damping-wing upper limit);
* :class:`SampleObs` -- posterior samples of log N from the Voigt fit, turned into a
  tabulated 1-D kernel density. With tahr's flat prior on log N the Voigt posterior
  density evaluated at the Cloudy-predicted column *is* the Cloudy likelihood (importance
  identity), so this is the default when a chain exists; the KDE also carries the
  one-sidedness of a column that railed at its prior floor;
* :class:`JointSampleObs` -- a Gaussian mixture over several columns at once, either the
  ions of one component (``ComponentObs.joint``) or any set of ``(component, ion)`` keys
  of the system (``SystemObs.joint``), for the cases where the Voigt posterior correlates
  columns: saturated lines sharing ``b``, or blended components trading column density;
* :class:`Predicted` -- no data; the ion is only predicted (held-out ions).

Every term is vectorised: ``log_prob(x)`` takes a batch of predicted log N values.

Readers build a :class:`SystemObs` from tahr MCMC outputs (``tahr_mcmc.json`` +
``tahr_mcmc_samples.npz``) or from a long-format CSV.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import log_ndtr, logsumexp

__all__ = [
    "IonObs",
    "Detection",
    "UpperLimit",
    "LowerLimit",
    "Range",
    "SampleObs",
    "JointSampleObs",
    "Predicted",
    "ComponentObs",
    "SystemObs",
    "from_tahr_mcmc",
    "from_table",
    "merge_table",
    "parse_prior_box",
    "key_str",
]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _norm_key(key):
    """Normalise a joint-term key: ``"CIV"`` stays a string, ``["c0", "CIV"]`` -> ``("c0", "CIV")``."""
    if isinstance(key, str):
        if "/" in key:
            comp, ion = key.split("/", 1)
            return (comp, ion)
        return key
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return (str(key[0]), str(key[1]))
    raise TypeError(f"joint keys must be ion names or (component, ion) pairs, got {key!r}")


def key_str(key) -> str:
    """``("c0", "CIV")`` -> ``"c0/CIV"``; strings pass through."""
    return key if isinstance(key, str) else f"{key[0]}/{key[1]}"


class IonObs:
    """Base class: ``kind``, vectorised ``log_prob``, and a summary for plots."""

    kind: str = "base"

    def log_prob(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def summary(self) -> dict[str, float]:
        """``{"value", "lo", "hi"}`` (log N; lo/hi = 16/84 percentiles or the limit)."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind}
        d.update(self.summary)
        return d


@dataclass(frozen=True)
class Detection(IonObs):
    logN: float
    sig_lo: float
    sig_hi: float | None = None
    kind: str = field(default="det", init=False)

    def __post_init__(self) -> None:
        if self.sig_hi is None:
            object.__setattr__(self, "sig_hi", self.sig_lo)
        if self.sig_lo <= 0 or self.sig_hi <= 0:
            raise ValueError("Detection needs positive errors")

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        sig = np.where(x < self.logN, self.sig_lo, self.sig_hi)
        z = (x - self.logN) / sig
        return -0.5 * z * z - _LOG_SQRT_2PI - math.log(0.5 * (self.sig_lo + self.sig_hi))

    @property
    def summary(self) -> dict[str, float]:
        return {"value": self.logN, "lo": self.logN - self.sig_lo, "hi": self.logN + self.sig_hi,
                "lo2": self.logN - 2.0 * self.sig_lo, "hi2": self.logN + 2.0 * self.sig_hi}


@dataclass(frozen=True)
class UpperLimit(IonObs):
    logN: float
    sigma_dex: float = 0.1
    hard: bool = False
    kind: str = field(default="upper", init=False)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.hard:
            return np.where(x <= self.logN, 0.0, -np.inf)
        return log_ndtr((self.logN - x) / self.sigma_dex)

    @property
    def summary(self) -> dict[str, float]:
        return {"value": self.logN, "lo": -np.inf, "hi": self.logN}


@dataclass(frozen=True)
class LowerLimit(IonObs):
    logN: float
    sigma_dex: float = 0.1
    hard: bool = False
    kind: str = field(default="lower", init=False)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.hard:
            return np.where(x >= self.logN, 0.0, -np.inf)
        return log_ndtr((x - self.logN) / self.sigma_dex)

    @property
    def summary(self) -> dict[str, float]:
        return {"value": self.logN, "lo": self.logN, "hi": np.inf}


@dataclass(frozen=True)
class Range(IonObs):
    """Flat in log N on ``[lo, hi]``: ``log Phi((x - lo)/sigma) + log Phi((hi - x)/sigma)``.

    For a column the data bound on both sides without measuring it -- a saturated H I
    between its AOD lower limit and its damping-wing upper limit. With the uniform grid
    prior on the column axis, prior x Range is flat on ``[lo, hi]``. The edges are soft
    (``sigma_dex``) so the likelihood is never ``-inf`` and walkers jittered off the MAP
    are never stranded outside the box; at an edge the term is ``log 1/2``.
    """

    lo: float
    hi: float
    sigma_dex: float = 0.05
    kind: str = field(default="range", init=False)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.lo) and np.isfinite(self.hi) and self.hi > self.lo):
            raise ValueError(f"Range needs finite lo < hi, got [{self.lo}, {self.hi}]")
        if not self.sigma_dex > 0:
            raise ValueError("Range needs a positive sigma_dex")

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return log_ndtr((x - self.lo) / self.sigma_dex) + log_ndtr((self.hi - x) / self.sigma_dex)

    @property
    def summary(self) -> dict[str, float]:
        """``value`` is the midpoint, ``lo``/``hi`` the box edges."""
        return {"value": 0.5 * (self.lo + self.hi), "lo": self.lo, "hi": self.hi}

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["sigma_dex"] = self.sigma_dex
        return d


class SampleObs(IonObs):
    """Tabulated Gaussian KDE of posterior samples of log N.

    The log density is evaluated on ``n_grid`` points spanning the samples plus ``pad``
    dex on each side and interpolated linearly; beyond the table it continues as the
    Gaussian tail of the edge kernel, so it is smooth and never ``-inf``.
    """

    kind = "samples"

    def __init__(self, samples: np.ndarray, *, bandwidth: float | None = None, n_grid: int = 2001, pad: float = 1.0):
        s = np.asarray(samples, dtype=float).ravel()
        s = s[np.isfinite(s)]
        if s.size < 10:
            raise ValueError("SampleObs needs at least 10 finite samples")
        self.samples = s
        self.n = int(s.size)
        std = float(np.std(s))
        if bandwidth is None:
            bandwidth = max(std * self.n ** (-0.2), 1e-3)  # Scott's rule, floored
        self.bandwidth = float(bandwidth)
        self.x_lo = float(s.min() - pad)
        self.x_hi = float(s.max() + pad)
        self.grid = np.linspace(self.x_lo, self.x_hi, int(n_grid))
        lp = np.empty(self.grid.size)
        step = 200_000 // max(1, self.n // 64 + 1)
        step = max(16, min(step, self.grid.size))
        for i in range(0, self.grid.size, step):
            g = self.grid[i:i + step, None]
            z = (g - s[None, :]) / self.bandwidth
            lp[i:i + step] = logsumexp(-0.5 * z * z, axis=1)
        lp -= math.log(self.n) + math.log(self.bandwidth) + _LOG_SQRT_2PI
        self.log_pdf = lp
        q = np.quantile(s, [0.16, 0.5, 0.84, 0.95, 0.02275, 0.97725])
        self.q16, self.median, self.q84, self.q95, self.q023, self.q977 = (float(v) for v in q)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        lp = np.interp(x, self.grid, self.log_pdf)
        below = x < self.x_lo
        above = x > self.x_hi
        if np.any(below):
            d = (x[below] - self.x_lo) / self.bandwidth
            lp[below] = self.log_pdf[0] - 0.5 * d * d
        if np.any(above):
            d = (x[above] - self.x_hi) / self.bandwidth
            lp[above] = self.log_pdf[-1] - 0.5 * d * d
        return lp

    @property
    def summary(self) -> dict[str, float]:
        """Median, 16/84 (``lo``/``hi``) and 2.3/97.7 (``lo2``/``hi2``) percentiles of the samples."""
        return {"value": self.median, "lo": self.q16, "hi": self.q84, "lo2": self.q023, "hi2": self.q977}

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(n=self.n, bandwidth=self.bandwidth, q95=self.q95)
        return d


class JointSampleObs:
    """Gaussian-mixture density over several log columns at once.

    ``keys`` are ion names (a term inside one :class:`ComponentObs`) or ``(component, ion)``
    pairs (a system-level term in :class:`SystemObs`). Fitted once with scikit-learn
    (``n_components`` diagonal Gaussians by default), evaluated with a NumPy log-sum-exp. ``clamp`` maps a key to
    ``"upper"`` or ``"lower"``: on the free side of the training median the predicted value
    is replaced by the median, which turns a saturated or undetected ion into a flat
    plateau (the legacy ``one_sided_mode="clamp"``). Pass ``gmm`` to reuse a fitted
    ``sklearn.mixture.GaussianMixture``.
    """

    kind = "joint"

    def __init__(
        self,
        samples: np.ndarray,
        keys: Sequence,
        *,
        n_components: int = 30,
        covariance: str = "diag",
        max_samples: int = 200_000,
        seed: int = 42,
        clamp: Mapping | None = None,
        gmm=None,
    ):
        self.keys = tuple(_norm_key(k) for k in keys)
        X = np.asarray(samples, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.keys):
            raise ValueError("samples must be (n, k) with k == len(keys)")
        X = X[np.all(np.isfinite(X), axis=1)]
        rng = np.random.default_rng(seed)
        if X.shape[0] > max_samples:
            X = X[rng.choice(X.shape[0], max_samples, replace=False)]
        self.n = int(X.shape[0])
        self.medians = np.median(X, axis=0)
        self.clamp = {_norm_key(k): str(side) for k, side in (clamp or {}).items()}
        for k in self.clamp:
            if k not in self.keys:
                raise KeyError(f"clamp key {k!r} not in {self.keys}")
        if gmm is None:
            from sklearn.mixture import GaussianMixture

            gmm = GaussianMixture(n_components=int(n_components), covariance_type=covariance, random_state=seed)
            gmm.fit(X)
        self.covariance = str(gmm.covariance_type)
        self.n_components = int(gmm.n_components)
        self.weights = np.asarray(gmm.weights_, dtype=float)
        self.means = np.asarray(gmm.means_, dtype=float)  # (m, k)
        k = len(self.keys)
        if self.covariance == "diag":
            self.vars = np.asarray(gmm.covariances_, dtype=float)  # (m, k)
            self._log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars), axis=1)
        elif self.covariance == "full":
            covs = np.asarray(gmm.covariances_, dtype=float)  # (m, k, k)
            self._prec = np.linalg.inv(covs)
            _, logdet = np.linalg.slogdet(covs)
            self._log_norm = -0.5 * (k * math.log(2.0 * math.pi) + logdet)
        else:
            raise ValueError("covariance must be 'diag' or 'full'")

    @property
    def ions(self) -> tuple:
        """Backwards-compatible alias of :attr:`keys`."""
        return self.keys

    def _clamped(self, X: np.ndarray) -> np.ndarray:
        if not self.clamp:
            return X
        X = X.copy()
        for key, side in self.clamp.items():
            j = self.keys.index(key)
            med = self.medians[j]
            if side == "upper":
                X[:, j] = np.maximum(X[:, j], med)
            else:
                X[:, j] = np.minimum(X[:, j], med)
        return X

    def log_prob(self, X: np.ndarray) -> np.ndarray:
        """``(B, k)`` predicted log columns (column order = ``self.keys``) -> ``(B,)``."""
        X = self._clamped(np.atleast_2d(np.asarray(X, dtype=float)))
        d = X[:, None, :] - self.means[None, :, :]  # (B, m, k)
        if self.covariance == "diag":
            q = np.sum(d * d / self.vars[None, :, :], axis=2)
        else:
            q = np.einsum("bmi,mij,bmj->bm", d, self._prec, d)
        comp = np.log(self.weights)[None, :] + self._log_norm[None, :] - 0.5 * q
        return logsumexp(comp, axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "keys": [key_str(k) for k in self.keys], "n": self.n,
                "n_components": self.n_components, "covariance": self.covariance,
                "clamp": {key_str(k): s for k, s in self.clamp.items()},
                "medians": {key_str(k): float(m) for k, m in zip(self.keys, self.medians)}}


@dataclass(frozen=True)
class Predicted(IonObs):
    kind: str = field(default="predicted", init=False)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(np.shape(x), dtype=float)

    @property
    def summary(self) -> dict[str, float]:
        return {"value": np.nan, "lo": np.nan, "hi": np.nan}


@dataclass
class ComponentObs:
    label: str
    ions: dict[str, IonObs] = field(default_factory=dict)
    joint: JointSampleObs | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. logT samples, v, b

    def __post_init__(self) -> None:
        if self.joint is not None:
            for key in self.joint.keys:
                if not isinstance(key, str):
                    raise ValueError("a component-level joint term is keyed by ion names; use SystemObs.joint for (component, ion) keys")
                if key not in self.ions:
                    raise ValueError(f"joint term ion {key!r} must also have a marginal in ions (for plots)")

    @property
    def ion_names(self) -> tuple[str, ...]:
        return tuple(self.ions)

    def marginal_ions(self) -> tuple[str, ...]:
        """Ions scored by their own 1-D term (those in the component joint term are not)."""
        joint = set(self.joint.keys) if self.joint is not None else set()
        return tuple(i for i in self.ions if i not in joint)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "ions": {ion: obs.to_dict() for ion, obs in self.ions.items()},
            "joint": None if self.joint is None else self.joint.to_dict(),
            "extra": {k: (v if np.isscalar(v) or isinstance(v, str) else "array") for k, v in self.extra.items()},
        }


@dataclass
class SystemObs:
    name: str
    z: float
    components: list[ComponentObs] = field(default_factory=list)
    galaxy: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    joint: JointSampleObs | None = None  # system-level term over (component, ion) keys

    def __post_init__(self) -> None:
        if self.joint is not None:
            have = set(self.keys())
            for key in self.joint.keys:
                if isinstance(key, str) or key not in have:
                    raise ValueError(f"system joint key {key!r} must be a (component, ion) pair present in the components")

    def component(self, label: str) -> ComponentObs:
        for c in self.components:
            if c.label == label:
                return c
        raise KeyError(f"no component {label!r}; have {[c.label for c in self.components]}")

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(c.label for c in self.components)

    def keys(self) -> list[tuple[str, str]]:
        return [(c.label, ion) for c in self.components for ion in c.ions]

    def ions(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for c in self.components:
            for ion in c.ions:
                seen.setdefault(ion, None)
        return tuple(seen)

    def jointly_scored(self) -> set[tuple[str, str]]:
        """Keys whose likelihood comes from a joint term rather than their own 1-D term."""
        out: set[tuple[str, str]] = set()
        if self.joint is not None:
            out.update(self.joint.keys)
        for c in self.components:
            if c.joint is not None:
                out.update((c.label, ion) for ion in c.joint.keys)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "z": self.z, "source": self.source, "galaxy": dict(self.galaxy),
                "components": [c.to_dict() for c in self.components],
                "joint": None if self.joint is None else self.joint.to_dict()}

    def describe(self) -> str:
        lines = [f"SystemObs {self.name} z={self.z} ({self.source})"]
        for c in self.components:
            parts = []
            for ion, obs in c.ions.items():
                s = obs.summary
                if obs.kind == "upper":
                    parts.append(f"{ion} < {s['value']:.2f}")
                elif obs.kind == "lower":
                    parts.append(f"{ion} > {s['value']:.2f}")
                elif obs.kind == "range":
                    parts.append(f"{ion} in [{s['lo']:.2f},{s['hi']:.2f}] (flat)")
                elif obs.kind == "predicted":
                    parts.append(f"{ion} (pred)")
                else:
                    parts.append(f"{ion} {s['value']:.2f} [{s['lo']:.2f},{s['hi']:.2f}]")
            joint = f" joint({','.join(c.joint.keys)})" if c.joint is not None else ""
            lines.append(f"  {c.label}: " + "; ".join(parts) + joint)
        if self.joint is not None:
            lines.append(f"  system joint GMM over {len(self.joint.keys)} columns ({self.joint.n_components} comps, {self.joint.covariance})")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- readers
_PRIOR_RE = re.compile(r"\(([-+0-9.eE]+),\s*([-+0-9.eE]+)\)")


def parse_prior_box(spec: str) -> tuple[float, float]:
    """``"Jeffreys/LogUniform(1e+10, 1e+16)"`` -> ``(10.0, 16.0)`` (log10 bounds)."""
    m = _PRIOR_RE.search(str(spec))
    if m is None:
        raise ValueError(f"cannot parse prior spec {spec!r}")
    lo, hi = float(m.group(1)), float(m.group(2))
    if "Log" in spec or "Jeffreys" in spec:
        return math.log10(lo), math.log10(hi)
    return lo, hi


_TAHR_N_RE = re.compile(r"^absorber_(\d+)_N_([A-Za-z]+)$")


def from_tahr_mcmc(
    mcmc_dir: str | Path,
    *,
    name: str | None = None,
    z: float | None = None,
    layout_json: str | Path | None = None,
    absorbers: Sequence[int] | None = None,
    labels: Mapping[int, str] | None = None,
    ions: Sequence[str] | None = None,
    exclude_ions: Sequence[str] = (),
    ceiling_ions: Sequence[str] = (),
    ranges: Mapping[str, Sequence[float]] | None = None,
    use_samples: bool = True,
    floor_dex: float = 0.3,
    limit_quantile: float = 0.95,
    limit_sigma_dex: float = 0.1,
    linear_limit_quantile: float = 0.9545,
    promote: Sequence[str] = (),
    max_samples: int = 50_000,
    joint: bool | str = False,
    joint_kwargs: Mapping[str, Any] | None = None,
    galaxy: Mapping[str, Any] | None = None,
    seed: int = 0,
    samples_path: str | Path | None = None,
) -> SystemObs:
    """Build a :class:`SystemObs` from a tahr MCMC output directory.

    Reads ``tahr_mcmc.json`` (log-N quantiles + the prior box per parameter) and, when
    ``use_samples``, ``tahr_mcmc_samples.npz`` (``{name: (n_walkers, n_samples)}``).
    Component labels come from ``absorber_layout`` in ``layout_json`` (the fit's
    ``tahr.json``) or from ``labels``; otherwise ``absorber_<i>``. A column whose median
    sits within ``floor_dex`` of its prior floor is treated as an upper limit at the
    ``limit_quantile`` of its samples (with a joint term it is clamped instead).
    ``joint`` is ``False``, ``"component"`` (one GMM per component) or ``"system"`` (one GMM
    over every selected column, which also captures correlations between blended components). ``exclude_ions`` drops those ions from every component (and
    from any joint term) -- e.g. the warm-phase O VI of a cool-phase-only model. ``ceiling_ions``
    keep those ions but only as UPPER LIMITS (the ``limit_quantile`` of the samples, never in a joint
    term): the modelled phase may not exceed the observed column, the rest belongs to another phase.
    Entries of either may be ``"<label>/<ion>"`` to apply to one component only (e.g. O VI fitted in
    one cloud but only a ceiling in its blended neighbour, within ONE fit so their joint term survives).
    ``ranges`` maps ``"<label>/<ion>"`` or a bare ``"<ion>"`` (every component; the per-component key
    wins) to ``(lo, hi)`` or ``(lo, hi, sigma_dex)``: that column enters as a flat :class:`Range`
    instead of its Voigt posterior and never enters a joint term -- dropping it before the GMM is
    fitted marginalizes it out of the joint density. Meant for a saturated H I, whose Voigt posterior
    reflects the prior and the line-shape model more than the data. A key that matches no selected column raises, so a
    typo cannot silently fall back to the Voigt posterior; so does a column both ranged and ceilinged.

    In-fit upper limits: a column the Voigt MCMC sampled UNIFORM IN LINEAR N (its prior_spec reads
    ``Uniform(...)``) is a non-detection by construction. It enters as an :class:`UpperLimit` at the
    ``linear_limit_quantile`` (0.9545: one-sided 2 sigma; a null measurement gives exactly 2 sigma_N) of its samples,
    never in a joint term and whatever ``ceiling_ions`` says -- the floor-distance railing test does not apply (its
    floor is a linear number there). ``promote`` (``"<label>/<ion>"`` or ``"<ion>"``) lists flat-N columns the user
    has promoted to detections: every chain row is importance-resampled with weight 10**(-log N) per promoted column,
    which turns their prior back into log-uniform (so the KDE/GMM importance identity holds) while every other
    column keeps its joint distribution; they then enter like any fitted column. The resampling's effective sample
    size is recorded in the returned ``source``.
    """
    mcmc_dir = Path(mcmc_dir)
    joint_mode = {False: None, None: None, True: "component"}.get(joint, joint)
    if joint_mode not in (None, "component", "system"):
        raise ValueError("joint must be False, 'component' or 'system'")
    samples = None
    if use_samples:
        npz_path = Path(samples_path) if samples_path is not None else mcmc_dir / "tahr_mcmc_samples.npz"
        if not npz_path.is_file():
            cands = sorted(mcmc_dir.glob("*_samples.npz"))
            if not cands:
                raise FileNotFoundError(f"no samples npz in {mcmc_dir}")
            npz_path = cands[0]
        samples = np.load(npz_path)
    elif joint_mode is not None:
        raise ValueError("a joint term needs use_samples=True")
    json_path = mcmc_dir / "tahr_mcmc.json"
    if json_path.is_file():
        meta = json.loads(json_path.read_text())
        params = meta["params"]
        prior_spec = meta.get("diagnostics", {}).get("prior_spec", {})
    elif samples is not None:
        # samples-only directory (no collected json): quantiles from the chain, no prior floors
        params = {}
        for key in samples.files:
            if _TAHR_N_RE.match(key):
                flat = np.asarray(samples[key], dtype=float).reshape(-1)
                q = np.quantile(flat, [0.16, 0.5, 0.84])
                params[key] = {"median": float(q[1]), "q16": float(q[0]), "q84": float(q[2]), "is_log": True}
        prior_spec = {}
    else:
        raise FileNotFoundError(f"{json_path} not found and use_samples=False")

    label_map: dict[int, str] = {}
    if layout_json is not None:
        fit = json.loads(Path(layout_json).read_text())
        for i, (lab, _ions) in enumerate(fit.get("absorber_layout", [])):
            label_map[i] = str(lab)
        if z is None:
            z = fit.get("z")
        if name is None:
            name = fit.get("system")
    if labels:
        label_map.update({int(k): str(v) for k, v in labels.items()})
    if z is None:
        raise ValueError("z must be given (or a layout_json carrying it)")

    found: dict[int, dict[str, str]] = {}
    for pname in params:
        m = _TAHR_N_RE.match(pname)
        if m is None:
            continue
        i, ion = int(m.group(1)), m.group(2)
        if absorbers is not None and i not in absorbers:
            continue
        if ions is not None and ion not in ions:
            continue
        if ion in exclude_ions or f"{label_map.get(i, f'absorber_{i}')}/{ion}" in exclude_ions:
            continue
        found.setdefault(i, {})[ion] = pname
    if not found:
        raise ValueError("no absorber_<i>_N_<ion> parameters selected")

    def _flat_n(pname: str) -> bool:
        return str(prior_spec.get(pname, "")).startswith("Uniform")

    promote = tuple(promote or ())
    promoted: set[str] = set()
    for i, cols in found.items():
        lab = label_map.get(i, f"absorber_{i}")
        for ion, pname in cols.items():
            if f"{lab}/{ion}" in promote or ion in promote:
                if not _flat_n(pname):
                    raise ValueError(f"promote {lab}/{ion}: {pname} was not sampled flat in N ({prior_spec.get(pname)!r})")
                promoted.add(pname)
    unused_promote = [k for k in promote if not any(
        k in (f"{label_map.get(i, f'absorber_{i}')}/{ion}", ion) for i, cols in found.items() for ion in cols)]
    if unused_promote:
        raise ValueError(f"promote {unused_promote} match no selected column")
    resample_note = ""
    if promoted:
        if samples is None:
            raise ValueError("promote needs use_samples=True")
        logw = np.zeros(np.asarray(samples[next(iter(promoted))]).size)
        for pname in promoted:
            logw -= math.log(10.0) * np.asarray(samples[pname], dtype=float).reshape(-1)
        w = np.exp(logw - logw.max())
        ess = float(w.sum() ** 2 / np.sum(w * w))
        rs = np.random.default_rng(seed + 1)
        idx = rs.choice(w.size, size=w.size, replace=True, p=w / w.sum())
        samples = {k: np.asarray(samples[k], dtype=float).reshape(-1)[idx]
                   for k in (p for cols in found.values() for p in cols.values())}
        resample_note = f"; promoted {sorted(promoted)} (rows resampled by 10^-logN, ESS {ess:.0f} of {w.size})"
    ranges = dict(ranges or {})
    used_ranges: set[str] = set()

    rng = np.random.default_rng(seed)
    sel: np.ndarray | None = None  # common thinning so joint columns stay aligned
    components: list[ComponentObs] = []
    sys_cols: list[np.ndarray] = []
    sys_keys: list[tuple[str, str]] = []
    sys_clamp: dict[tuple[str, str], str] = {}
    kw = dict(joint_kwargs or {})
    user_clamp = {_norm_key(k): v for k, v in (kw.pop("clamp", None) or {}).items()}
    for i in sorted(found):
        label = label_map.get(i, f"absorber_{i}")
        ion_obs: dict[str, IonObs] = {}
        comp_cols: list[np.ndarray] = []
        comp_keys: list[str] = []
        comp_clamp: dict[str, str] = {}
        for ion, pname in found[i].items():
            q = params[pname]
            flat_n = _flat_n(pname)
            if flat_n:
                railed = False      # a flat-in-N column is a limit or a promoted detection, never "railed"
            else:
                floor_lo, _ = parse_prior_box(prior_spec[pname]) if pname in prior_spec else (-np.inf, np.inf)
                railed = (q["median"] - floor_lo) < floor_dex
            ceiling = ion in ceiling_ions or f"{label}/{ion}" in ceiling_ions
            rkey = f"{label}/{ion}" if f"{label}/{ion}" in ranges else (ion if ion in ranges else None)
            if flat_n and pname not in promoted:
                if rkey is not None:
                    raise ValueError(f"{label}/{ion} was sampled flat in N (an in-fit upper limit) and cannot be a range")
                if samples is None:
                    raise ValueError(f"{label}/{ion}: a flat-in-N limit needs the samples (use_samples=True)")
                flat = np.asarray(samples[pname], dtype=float).reshape(-1)
                ion_obs[ion] = UpperLimit(float(np.quantile(flat, linear_limit_quantile)), sigma_dex=limit_sigma_dex)
                continue
            if rkey is not None:
                if ceiling:
                    raise ValueError(f"{label}/{ion} is both a flat range and a ceiling/non-detection")
                ion_obs[ion] = Range(*(float(v) for v in ranges[rkey]))
                used_ranges.add(rkey)
                continue
            if ceiling:
                if samples is not None:
                    flat = np.asarray(samples[pname], dtype=float).reshape(-1)
                    ion_obs[ion] = UpperLimit(float(np.quantile(flat, limit_quantile)), sigma_dex=limit_sigma_dex)
                else:
                    ion_obs[ion] = UpperLimit(float(q["q84"]), sigma_dex=limit_sigma_dex)
                continue
            if samples is not None:
                flat = np.asarray(samples[pname], dtype=float).reshape(-1)
                if sel is None and flat.size > max_samples:
                    sel = rng.choice(flat.size, max_samples, replace=False)
                if sel is not None and flat.size == sel.size or (sel is not None and flat.size > sel.max()):
                    flat_use = flat[sel]
                else:
                    flat_use = flat
                obs: IonObs = SampleObs(flat_use)
                if railed and joint_mode is None:
                    obs = UpperLimit(float(np.quantile(flat_use, limit_quantile)), sigma_dex=limit_sigma_dex)
                comp_cols.append(flat_use)
                comp_keys.append(ion)
                if railed:
                    comp_clamp[ion] = "upper"
            elif railed:
                obs = UpperLimit(float(q["q84"]), sigma_dex=limit_sigma_dex)
            else:
                obs = Detection(float(q["median"]), float(q["median"] - q["q16"]), float(q["q84"] - q["median"]))
            ion_obs[ion] = obs
        jt = None
        if joint_mode == "component" and len(comp_keys) > 1:
            n = min(len(c) for c in comp_cols)
            X = np.column_stack([c[:n] for c in comp_cols])
            clamp = {**comp_clamp, **{k: v for k, v in user_clamp.items() if isinstance(k, str) and k in comp_keys}}
            jt = JointSampleObs(X, comp_keys, clamp=clamp, **kw)
        elif joint_mode == "system":
            for ion, col in zip(comp_keys, comp_cols):
                sys_cols.append(col)
                sys_keys.append((label, ion))
                if ion in comp_clamp:
                    sys_clamp[(label, ion)] = "upper"
        components.append(ComponentObs(label=label, ions=ion_obs, joint=jt))
    unused = sorted(set(ranges) - used_ranges)
    if unused:
        have = [f"{c.label}/{ion}" for c in components for ion in c.ions]
        raise ValueError(f"ranges {unused} match no selected column; have {have}")
    system_joint = None
    if joint_mode == "system" and len(sys_keys) > 1:
        n = min(len(c) for c in sys_cols)
        X = np.column_stack([c[:n] for c in sys_cols])
        clamp = {**sys_clamp, **{k: v for k, v in user_clamp.items() if not isinstance(k, str) and k in sys_keys}}
        system_joint = JointSampleObs(X, sys_keys, clamp=clamp, **kw)
    return SystemObs(name=str(name or mcmc_dir.parent.name), z=float(z), components=components,
                     galaxy=dict(galaxy or {}), source=f"tahr_mcmc:{mcmc_dir}{resample_note}", joint=system_joint)


def from_table(path: str | Path, *, name: str | None = None, z: float | None = None) -> SystemObs:
    """Long-format CSV: ``system, component, ion, kind, logN, err_lo, err_hi`` (kind in
    det/upper/lower/range/predicted; ``err_lo``/``err_hi`` are dex; for limits ``err_lo`` is the sigma).
    A ``range`` row reads its box from extra columns ``lo`` and ``hi`` (log N), ignores ``logN``, and
    takes ``err_lo`` as the edge softness ``sigma_dex`` when given (default 0.05)."""
    import pandas as pd

    t = pd.read_csv(path)
    if name is None:
        name = str(t["system"].iloc[0])
    if z is None:
        if "z" not in t.columns:
            raise ValueError("z must be given or be a column of the table")
        z = float(t["z"].iloc[0])
    comps: dict[str, ComponentObs] = {}
    for _, r in t.iterrows():
        kind = str(r["kind"]).lower()
        if kind == "det":
            err_hi = r.get("err_hi", r["err_lo"])
            if err_hi is None or (isinstance(err_hi, float) and math.isnan(err_hi)):
                err_hi = r["err_lo"]
            obs: IonObs = Detection(float(r["logN"]), float(r["err_lo"]), float(err_hi))
        elif kind == "upper":
            obs = UpperLimit(float(r["logN"]), sigma_dex=float(r.get("err_lo", 0.1) or 0.1))
        elif kind == "lower":
            obs = LowerLimit(float(r["logN"]), sigma_dex=float(r.get("err_lo", 0.1) or 0.1))
        elif kind == "range":
            if "lo" not in t.columns or "hi" not in t.columns:
                raise ValueError(f"{path}: a 'range' row needs 'lo' and 'hi' columns")
            sig = r.get("err_lo", np.nan)
            sig = 0.05 if sig is None or not np.isfinite(float(sig)) else float(sig)
            obs = Range(float(r["lo"]), float(r["hi"]), sigma_dex=sig)
        elif kind in ("predicted", "pred", "none"):
            obs = Predicted()
        else:
            raise ValueError(f"unknown kind {kind!r}")
        comps.setdefault(str(r["component"]), ComponentObs(label=str(r["component"]))).ions[str(r["ion"])] = obs
    return SystemObs(name=name, z=float(z), components=list(comps.values()), source=f"table:{path}")


def merge_table(obs: SystemObs, path: str | Path, *, exclude_ions: Sequence[str] = ()) -> list[str]:
    """Add the (component, ion) rows of a :func:`from_table` CSV to ``obs`` in place.

    For supplementary constraints on ions the Voigt fit never measured (e.g. equivalent-width
    placeholder limits): a row is added only when its component is modelled and the ion is not
    already observed there -- a fitted posterior is never overwritten. Returns one line per row
    saying what happened. Rows of ``exclude_ions`` are skipped.
    """
    extra = from_table(path, name=obs.name, z=obs.z)
    notes = []
    for ec in extra.components:
        try:
            comp = obs.component(ec.label)
        except KeyError:
            notes.append(f"skipped {ec.label}: component not modelled")
            continue
        for ion, term in ec.ions.items():
            if ion in exclude_ions or f"{ec.label}/{ion}" in exclude_ions:
                notes.append(f"excluded {ec.label}/{ion} (table row ignored)")
                continue
            if ion in comp.ions:
                notes.append(f"kept fitted {ec.label}/{ion} (table row ignored)")
                continue
            comp.ions[ion] = term
            notes.append(f"added {ec.label}/{ion} {term.kind}")
    obs.source += f" + table:{path}"
    return notes
