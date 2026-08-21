"""FrozenModelSpec — a picklable, jax-free snapshot of one sampling problem.

Built on the JAX side by :func:`tahr.mcmc.backends.freeze_model_spec` (which
walks the pipeline in the canonical ``walk_param_specs`` order and asserts its
names match the registry), consumed by :class:`tahr.fastlike.model.NumpyLogPosterior`.
Everything here is plain numpy / Python data: it crosses process boundaries by
fork COW or a single pickle, and the workers never import jax.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["FrozenModelSpec", "AbsorberSpec", "ContinuumSpec", "PieceSpec",
           "MarginalContinuumSpec"]


# A parameter source: ("x", i) reads sampled-axis entry i (physical = 10**x[i]
# when the axis is log), ("const", v) is a frozen PHYSICAL value.
Source = tuple


@dataclass(frozen=True)
class AbsorberSpec:
    z: float
    lam0_aa: np.ndarray          # (n_lines,)
    gamma_hz: np.ndarray
    fosc: np.ndarray
    mass_amu: np.ndarray
    ion_idx: np.ndarray          # (n_lines,) int
    N_src: tuple                 # per distinct ion: Source (axis is log10 N)
    v_src: Source                # km/s (linear axis)
    broadening_kind: str         # thermal | turb_frac | per_ion_total | frozen
    broadening: dict             # kind-specific Sources / constants


@dataclass(frozen=True)
class PieceSpec:
    """One continuum piece: static domain + sources for its free parameters.

    ``loc_src`` (per interior knot) and ``coef_src`` (per knot value) are
    Sources — sampled entries read the x-vector (locations arrive as PHYSICAL
    positions from their ordered group; coefficient axis values ARE the
    coefficients), frozen ones are constants. ``coef_src`` is None when the
    coefficients are marginalized. ``eval_sel`` indexes the eval-pixel arrays
    where this piece's (static) domain applies.
    """

    dom_lo: float
    dom_hi: float
    bc_type: str
    anchor_edges: bool
    loc_src: tuple
    coef_src: tuple | None
    eval_sel: np.ndarray
    chunk_ids: np.ndarray        # chunks intersecting the domain (chunked mode)


@dataclass(frozen=True)
class ContinuumSpec:
    """General continuum: marginalized or sampled coefficients, locations
    sampled or frozen — every combination the JAX side supports."""

    pieces: tuple                # PieceSpec, ...
    marginal: bool
    c0_eval: np.ndarray          # (n_eval,) 1 − Σ domain indicators (static)
    mu: np.ndarray | None        # (n_c,) Gaussian prior mean (marginal only)
    sigma_c: np.ndarray | None
    lsf_base_full: np.ndarray | None   # LSF(0) on the full grid (chunked mode)
    coef_names: tuple = ()

    @property
    def locations_static(self) -> bool:
        return all(kind == "const" for p in self.pieces for kind, _ in p.loc_src)


# Back-compat alias (pre-generalization name)
MarginalContinuumSpec = ContinuumSpec


@dataclass(frozen=True)
class FrozenModelSpec:
    # --- sampled-space transforms (mirror tahr.mcmc.axis / ordering) ---
    n_params: int
    param_names: tuple
    lo_axis: np.ndarray
    hi_axis: np.ndarray
    axis_log: np.ndarray         # bool: sampling axis is log10(value)
    prior_log: np.ndarray        # bool: requested prior is log-flat
    ordered_groups: tuple        # ((idx array, lo, hi), ...)

    # --- data / evaluation geometry ---
    mode: str                    # "chunked" (InstrumentLSF) | "identity"
    n_wave: int
    wave_eval: np.ndarray        # wavelengths at eval pixels
    eval_idx: np.ndarray | None  # chunked: full-grid indices of eval px; identity: None
    sel_full: np.ndarray         # full-grid indices of MASKED (likelihood) px
    flux_sel: np.ndarray
    inv_var_sel: np.ndarray

    # --- LSF (chunked mode only) ---
    kernels: np.ndarray | None       # (n_chunks, klen_max), symmetric zero-pad
    chunk_starts: np.ndarray | None
    chunk_stops: np.ndarray | None
    max_chunk_len: int
    pad_mode: str

    # --- model ---
    absorbers: tuple             # AbsorberSpec, ...
    continuum: ContinuumSpec | None

    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.mode in ("chunked", "identity")
        assert len(self.param_names) == self.n_params
