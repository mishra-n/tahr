"""Vectorised log-likelihood of predicted columns given a :class:`SystemObs`.

:class:`LikelihoodTerms` compiles the observation set against the key order of a
:class:`~tahr.cloudy.model.CloudModel` once, so each evaluation is a handful of
NumPy calls over the whole walker batch: per-ion terms index single columns of the
``(B, n_keys)`` prediction matrix, joint (GMM) terms -- per component or system-level --
gather their columns.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .observations import IonObs, JointSampleObs, Predicted, SystemObs

__all__ = ["LikelihoodTerms", "log_likelihood"]


class LikelihoodTerms:
    """Vectorised log-likelihood of predicted columns given a :class:`SystemObs`, compiled once
    per key order.

    Each observed ion becomes one term on its column of the prediction matrix (its
    :class:`IonObs` ``log_prob``), unless it is :class:`Predicted` (reported, not scored)
    or scored by a joint-sample term. Each joint-sample observation (per component, and
    the system-level one) becomes one term on the columns it gathers. Calling the object
    with ``pred (B, n_keys)`` returns the summed log-likelihood ``(B,)``; rows with any
    non-finite prediction get ``-inf``.

    Parameters
    ----------
    obs : SystemObs
        The observations.
    keys : sequence of (str, str)
        ``(component, ion)`` order of the prediction columns, e.g. ``CloudModel.keys``.

    Attributes
    ----------
    marginal : list of (int, IonObs)
        Column index and observation of each per-ion term.
    joint : list of (ndarray, JointSampleObs)
        Column indices and observation of each joint term.
    n_terms : int
        Number of terms.

    Raises
    ------
    KeyError
        If an observed ``(component, ion)`` has no column in ``keys``.
    """

    def __init__(self, obs: SystemObs, keys: Sequence[tuple[str, str]]):
        self.keys = [tuple(k) for k in keys]
        index = {k: i for i, k in enumerate(self.keys)}
        self.marginal: list[tuple[int, IonObs]] = []
        self.joint: list[tuple[np.ndarray, JointSampleObs]] = []
        jointly = obs.jointly_scored()
        missing = []
        for comp in obs.components:
            for ion, term in comp.ions.items():
                key = (comp.label, ion)
                if key not in index:
                    missing.append(key)
                    continue
                if isinstance(term, Predicted) or key in jointly:
                    continue
                self.marginal.append((index[key], term))
            if comp.joint is not None:
                cols = []
                for ion in comp.joint.keys:
                    key = (comp.label, ion)
                    if key not in index:
                        missing.append(key)
                    else:
                        cols.append(index[key])
                if len(cols) == len(comp.joint.keys):
                    self.joint.append((np.array(cols), comp.joint))
        if obs.joint is not None:
            cols = []
            for key in obs.joint.keys:
                if key not in index:
                    missing.append(key)
                else:
                    cols.append(index[key])
            if len(cols) == len(obs.joint.keys):
                self.joint.append((np.array(cols), obs.joint))
        if missing:
            raise KeyError(f"observations without a model prediction: {missing}")
        self.n_terms = len(self.marginal) + len(self.joint)

    def __call__(self, pred: np.ndarray) -> np.ndarray:
        """``pred (B, n_keys)`` -> ``(B,)``; rows with any NaN prediction get ``-inf``."""
        pred = np.atleast_2d(np.asarray(pred, dtype=float))
        lp = np.zeros(pred.shape[0], dtype=float)
        for j, term in self.marginal:
            lp += term.log_prob(pred[:, j])
        for cols, term in self.joint:
            lp += term.log_prob(pred[:, cols])
        bad = ~np.all(np.isfinite(pred), axis=1)
        lp[bad] = -np.inf
        return lp


def log_likelihood(pred: np.ndarray, obs: SystemObs, keys: Sequence[tuple[str, str]]) -> np.ndarray:
    """One-off convenience; build :class:`LikelihoodTerms` once for repeated use."""
    return LikelihoodTerms(obs, keys)(pred)
