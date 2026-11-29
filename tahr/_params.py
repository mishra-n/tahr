"""Canonical free-parameter enumeration for a pipeline — the single source of truth.

Both the Levenberg-Marquardt fit (:mod:`tahr.fit`) and the MCMC layer
(:mod:`tahr.mcmc`) need to know *what* free parameters a pipeline has, with their
names, bounds, log/linear axis, and (for the fit) which leaf to freeze. That
knowledge lives in one place, with each model component:
:class:`~tahr.broadening.Broadening` subclasses,
:class:`~tahr.absorber.VoigtAbsorber`, and :class:`~tahr.continuum.ContinuumMosaic`
each expose a ``param_specs`` method, and :func:`walk_param_specs` stitches them
together in flat order.

**Flat-order contract.** The order MUST match equinox's leaf-flattening of the
trainable pytree (see :func:`tahr.fit._flatten_trainable`), because the covariance
matrix and the MCMC sample vector are indexed by it. The order is, per absorber:
all column densities (one per ion) → ``v`` → the broadening parameters in the
broadening module's own field-declaration order; then, per continuum piece: the
knot locations → the knot coefficients; then the wave offsets. For a
:class:`tahr.JointPipeline` the continuum block is every dataset's mosaic in dataset
order, pieces numbered globally. Each component's ``param_specs`` reproduces
exactly this, so the two stay aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

__all__ = ["ParamSpec", "walk_param_specs"]


@dataclass(frozen=True)
class ParamSpec:
    """Descriptor for one scalar free parameter of a pipeline.

    Attributes
    ----------
    name : str
        Canonical flat-order name, e.g. ``"absorber_0_N_HI"``, ``"continuum_0_coef2"``.
    raw : float
        Current value in the unconstrained (raw) space the fit operates in. For
        ``continuum_loc`` entries it is instead the knot's current PHYSICAL
        position (Å).
    lo, hi : float
        Physical hard bounds (the bijector's range). For ``continuum_loc`` entries
        they are the piece's wavelength domain (Å), shared by all its knots.
    uses_log : bool
        Whether the bijector is ``log_bounded`` (True, for N and T) or linear
        ``bounded`` (False). Also the MCMC sampling axis (log10 vs linear).
    kind : str
        Registry kind: ``"absorber"`` | ``"continuum_loc"`` | ``"continuum_coef"`` |
        ``"wave_offset"``.
    logical_kind : str
        Coarse kind for prior selection: ``"N"`` | ``"v"`` | ``"T"`` | ``"b"`` |
        ``"fturb"`` | ``"coef"`` | ``"loc"`` | ``"dv"``.
    freeze_key : str | None
        The ``frozen_params`` token gating this leaf (``"N"``/``"v"``/``"T"``/
        ``"b"``), or None for continuum parameters (which are not freezable).
    select : Callable
        Selector ``pipeline -> leaf`` used by ``equinox.tree_at`` to mask this
        parameter's leaf when frozen. Several specs that share one array leaf
        (e.g. per-ion N) carry the same selector.
    """

    name: str
    raw: float
    lo: float
    hi: float
    uses_log: bool
    kind: str
    logical_kind: str
    freeze_key: str | None
    select: Callable


def walk_param_specs(pipeline) -> list[ParamSpec]:
    """Enumerate a pipeline's free (non-frozen) parameters in flat order.

    The result lines up one-to-one with the LM trainable flat vector and the MCMC
    registry. (To also enumerate frozen leaves for the LM freeze mask, call an
    absorber's ``param_specs(index=..., include_frozen=True)`` directly.)
    """
    specs: list[ParamSpec] = []
    for i, absorber in enumerate(pipeline.absorbers):
        specs += absorber.param_specs(index=i)
    continua = getattr(pipeline, "continua", None)
    if continua is None:
        if pipeline.continuum is not None:
            specs += pipeline.continuum.param_specs(select_mosaic=lambda p: p.continuum)
    else:
        # tahr.JointPipeline: one mosaic per dataset, pieces numbered globally so
        # every name-based consumer (registry, priors, NumPy twin) is unchanged.
        offset = 0
        for k, mosaic in enumerate(continua):
            if mosaic is None:
                continue
            specs += mosaic.param_specs(select_mosaic=lambda p, k=k: p.continua[k],
                                        piece_offset=offset)
            offset += len(mosaic.pieces)
    # LAST, matching the declaration order of AbsorptionPipeline.wave_offsets.
    for i, off in enumerate(getattr(pipeline, "wave_offsets", ()) or ()):
        specs += off.param_specs(index=i)
    return specs
