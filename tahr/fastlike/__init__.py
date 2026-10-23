"""tahr.fastlike — fork-safe NumPy twin of the log-posterior for pool sampling.

HARD RULE: no module in this package references jax or tahr internals (a static
source-scan test enforces it) — the compute path is numpy/scipy only. Note that
``import tahr.fastlike`` still executes the parent package's ``__init__`` (which
imports jax) — irrelevant for the primary FORK pool (workers import nothing
post-fork) and harmless under the spawn fallback (jax stays idle: its thread
pools spawn at first op, and workers never run one). The jax-side builder that
produces a :class:`FrozenModelSpec` lives in ``tahr.mcmc.backends``.
"""

from .broadening_prior import DerivedBroadeningPrior
from .model import JointNumpyLogPosterior, NumpyLogPosterior, make_log_posterior
from .pool import NumpyPoolBackend
from .spec import AbsorberSpec, FrozenModelSpec, JointFrozenSpec, MarginalContinuumSpec

__all__ = [
    "NumpyLogPosterior",
    "JointNumpyLogPosterior",
    "make_log_posterior",
    "DerivedBroadeningPrior",
    "NumpyPoolBackend",
    "FrozenModelSpec",
    "JointFrozenSpec",
    "AbsorberSpec",
    "MarginalContinuumSpec",
]
