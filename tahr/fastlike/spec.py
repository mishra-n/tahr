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

__all__ = ["FrozenModelSpec", "JointFrozenSpec", "AbsorberSpec", "ContinuumSpec",
           "PieceSpec", "MarginalContinuumSpec", "WaveOffsetSpec"]


# A parameter source: ("x", i) reads sampled-axis entry i (physical = 10**x[i]
# when the axis is log), ("const", v) is a frozen PHYSICAL value.
Source = tuple


@dataclass(frozen=True)
class AbsorberSpec:
    """One absorber frozen for the NumPy twin: line data plus parameter sources."""

    z: float
    lam0_aa: np.ndarray          # (n_lines,)
    gamma_hz: np.ndarray
    fosc: np.ndarray
    mass_amu: np.ndarray
    ion_idx: np.ndarray          # (n_lines,) int
    N_src: tuple                 # per distinct ion: Source (axis is log10 N)
    v_src: Source                # km/s (linear axis)
    broadening_kind: str         # thermal | grouped_thermal | turb_frac | per_ion_total | frozen
    # kind-specific Sources / constants. grouped_thermal: ``T_srcs`` (one Source per ion group,
    # log axis), ``b_other_src`` and ``ion_to_group`` (int array: distinct-ion index -> group)
    broadening: dict


@dataclass(frozen=True)
class WaveOffsetSpec:
    """One fitted wavelength offset, pre-resolved against the eval grid.

    Mirrors :class:`tahr.waveoffset.WaveOffset`. The range test in
    ``waveoffset.factor`` is on the OBSERVED wavelength, which is static here, so
    the whole geometry collapses to one boolean mask over ``wave_eval`` computed
    once at freeze time — the twin then only multiplies ``(1 + dv/c)`` under it.

    ``mask`` uses the same inclusive ``lo <= lam <= hi`` test as the JAX side, and
    overlapping offsets compose multiplicatively, also matching it.
    """

    dv_src: Source               # km/s (linear axis)
    mask: np.ndarray             # (n_eval,) bool: pixels this offset shifts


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
        """True if every piece's knot locations are frozen constants (none sampled)."""
        return all(kind == "const" for p in self.pieces for kind, _ in p.loc_src)


# Back-compat alias (pre-generalization name)
MarginalContinuumSpec = ContinuumSpec


@dataclass(frozen=True)
class FrozenModelSpec:
    """Everything :class:`tahr.fastlike.model.NumpyLogPosterior` needs, as plain
    NumPy data: the sampling transforms, the likelihood pixels, the LSF, the
    absorbers and the continuum. Built by :func:`tahr.mcmc.backends.freeze_model_spec`;
    picklable, so it can be sent to worker processes."""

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
    # Applied to the OPTICAL-DEPTH wavelengths only, never to the continuum or the
    # LSF — mirroring tahr/pipeline.py. Empty for pipelines without offsets.
    wave_offsets: tuple = ()     # WaveOffsetSpec, ...

    # --- priors stated on derived quantities ---
    # DerivedBroadeningPrior terms (see fastlike/broadening_prior.py): priors on
    # (T, b_NT) applied while sampling (b_ref, f_turb). Plain picklable data, and
    # the SAME objects the JAX side uses -- one kernel, so the two cannot drift.
    derived_broadening: tuple = ()

    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.mode in ("chunked", "identity")
        assert len(self.param_names) == self.n_params


@dataclass(frozen=True)
class JointFrozenSpec:
    """Twin of a :class:`tahr.JointPipeline` problem: one :class:`FrozenModelSpec`
    per dataset, all reading the SAME global parameter vector. Their sampled-space
    transforms and priors are problem-level and identical, so the joint
    log-posterior is ``specs[0]``'s transform terms + the SUM of the per-dataset
    log-likelihoods (:class:`tahr.fastlike.model.JointNumpyLogPosterior`)."""

    specs: tuple                 # FrozenModelSpec, ... (dataset order)
    n_params: int
    labels: tuple = ()
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.specs, "JointFrozenSpec needs at least one dataset spec"
        assert all(s.n_params == self.n_params for s in self.specs)
