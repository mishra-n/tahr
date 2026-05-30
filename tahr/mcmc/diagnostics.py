"""Convergence diagnostics for ensemble chains (walkers treated as chains).

Emits the same ``diagnostics`` dict keys that ``tahr.plotting.plot_nuts_diagnostics``
reads, with NUTS-only keys (step_size, mean_tree_depth, n_divergences) filled by
sentinels so existing plotting keeps working.
"""

from __future__ import annotations

import numpy as np

__all__ = ["compute_diagnostics"]


def compute_diagnostics(samples_named, *, accept_prob, num_warmup, prior_spec,
                        ordering_notes=()):
    """samples_named: dict name -> (n_walkers, n_samples) in the sampling axis."""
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
