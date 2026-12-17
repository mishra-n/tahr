"""Convergence diagnostics for ensemble chains (walkers treated as chains).

Builds the ``diagnostics`` dict that :class:`~tahr.mcmc.MCMCResult` carries and that
``tahr.plotting.plot_mcmc_diagnostics`` reads. That plotter was first written for a
Hamiltonian sampler, so the keys that only make sense there (``step_size``,
``mean_tree_depth``, ``n_divergences``) are still emitted, filled with sentinels
(NaN, NaN, 0).
"""

from __future__ import annotations

import numpy as np

__all__ = ["compute_diagnostics", "gate_diagnostics"]


def compute_diagnostics(samples_named, *, accept_prob, num_warmup, prior_spec,
                        ordering_notes=()):
    """Split-R̂ and bulk/tail ESS per parameter (ArviZ), plus run metadata.

    Parameters
    ----------
    samples_named : dict of str -> array, shape ``(n_walkers, n_samples)``
        Post-burn samples on the sampling axis; each walker is treated as a chain.
    accept_prob : float
        Mean acceptance fraction, recorded as ``accept_prob``.
    num_warmup : int
        Burn-in steps discarded, recorded as ``num_warmup``.
    prior_spec : dict of str -> str
        Human-readable prior per parameter, recorded as ``prior_spec``.
    ordering_notes : sequence of str, optional
        Notes about the ordering constraints, recorded as ``ordering_notes``.

    Returns
    -------
    dict
        ``r_hat``, ``ess_bulk``, ``ess_tail`` (dicts by name), ``max_rhat``,
        ``min_ess_bulk``, the recorded inputs above, and the sentinel keys
        ``n_divergences`` (0), ``step_size`` and ``mean_tree_depth`` (NaN).
    """
    import arviz as az

    names = list(samples_named.keys())
    idata = az.from_dict(posterior=samples_named)
    summary = az.summary(idata, kind="diagnostics", round_to=None)
    r_hat = {n: float(summary.loc[n, "r_hat"]) for n in names}
    ess_bulk = {n: float(summary.loc[n, "ess_bulk"]) for n in names}
    ess_tail = {n: float(summary.loc[n, "ess_tail"]) for n in names}

    return {
        "r_hat": r_hat,
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "accept_prob": float(accept_prob),
        "n_divergences": 0,             # N/A for ensemble — sentinel for plot compatibility
        "step_size": float("nan"),      # N/A
        "mean_tree_depth": float("nan"),  # N/A
        "num_warmup": int(num_warmup),
        "prior_spec": prior_spec,
        "ordering_notes": list(ordering_notes),
        "max_rhat": float(max(r_hat.values())) if r_hat else float("nan"),
        "min_ess_bulk": float(min(ess_bulk.values())) if ess_bulk else float("nan"),
    }


def gate_diagnostics(samples_named):
    """Only what the stopping rule reads: ``r_hat`` and ``ess_bulk`` per parameter with their
    ``max_rhat`` and ``min_ess_bulk``, equal to :func:`compute_diagnostics`' values.

    Same ArviZ estimators, without the tail ESS and Monte Carlo errors that ``az.summary`` also
    computes, rounded the way ``az.summary`` rounds them. R-hat is the larger of the rank-normalized
    split R-hat of the values and of their distance from the median of ALL draws, as in
    ``az.summary``; ``az.rhat`` itself takes the median after dropping the middle draw of an odd
    number, which is not always the same number."""
    import arviz as az

    arrays = {n: np.asarray(v, dtype=float) for n, v in samples_named.items()}
    r_hat = {n: float(np.round(max(az.rhat(v, method="z_scale"),
                                   az.rhat(np.abs(v - np.median(v)), method="z_scale")), 2))
             for n, v in arrays.items()}
    ess_bulk = {n: float(np.round(az.ess(v, method="bulk"), 0)) for n, v in arrays.items()}
    return {"r_hat": r_hat, "ess_bulk": ess_bulk,
            "max_rhat": float(max(r_hat.values())) if r_hat else float("nan"),
            "min_ess_bulk": float(min(ess_bulk.values())) if ess_bulk else float("nan")}
