"""Spline-based continuum model.

A :class:`ContinuumMosaic` holds a tuple of :class:`ContinuumPiece` objects, one per
absorber. Each piece is a natural cubic spline through fittable knot positions and
values, centered on a rest wavelength and a velocity domain. The mosaic returns

.. code-block:: text

    continuum(λ) = 1 + Σ_i piece_i.deviation(λ)

so non-overlapping pieces compose additively and pieces outside their domain
contribute zero. There is no global Const1D shim like in the legacy code.

The cubic spline is implemented directly in JAX via the natural-cubic-spline
tridiagonal system (Numerical Recipes §3.3), solved with ``jnp.linalg.solve``.
That implementation is grad-stable because the tridiagonal matrix is symmetric
positive definite (every interior row is strictly diagonally dominant: diagonal
``2(h_{i-1}+h_i)`` exceeds the off-diagonal sum ``h_{i-1}+h_i``) for any
strictly-increasing knot positions — and :func:`tahr.bijectors.monotone_increasing`
guarantees that the LM optimizer always sees distinct knots.

The legacy package used a cubic spline via Astropy. We deliberately avoid
``interpax.CubicSpline`` because its construction uses ``lineax.linear_solve``
whose backward pass produces NaN under LM at some intermediate iterates.
"""

from __future__ import annotations

import logging
import warnings
from typing import Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._constants import C_KMS
from ._params import ParamSpec
from .bijectors import bounded, bounded_inv, monotone_increasing


def _cubic_spline_eval(
    x_query: jax.Array,
    x_knots: jax.Array,
    y_knots: jax.Array,
    bc_type: str = "natural",
) -> jax.Array:
    """Evaluate a cubic spline at ``x_query`` with selectable boundary condition.

    The spline is parameterized by the second derivatives ``M[i]`` at the knots,
    which satisfy a symmetric positive-definite tridiagonal system whose
    interior rows are the standard

    .. code-block:: text

        h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1}
            = 6 ( (y_{i+1}-y_i)/h_i - (y_i-y_{i-1})/h_{i-1} ).

    The boundary rows differ:

    * ``bc_type="natural"`` (default): ``M_0 = M_{n-1} = 0`` imposed; the linear
      system is ``(n - 2) × (n - 2)`` in ``M[1..n-2]``.
    * ``bc_type="clamped"``: zero first derivative at both endpoints. The system
      is the full ``n × n`` tridiagonal with boundary rows

      .. code-block:: text

          2 h_0 M_0 + h_0 M_1            = 6 (y_1 - y_0) / h_0
          h_{n-2} M_{n-2} + 2 h_{n-2} M_{n-1} = -6 (y_{n-1} - y_{n-2}) / h_{n-2}

      This matches ``scipy.interpolate.CubicSpline(..., bc_type='clamped')`` and
      the legacy ``make_interp_spline(..., bc_type='clamped')`` (the legacy
      Astropy continuum's choice).

    The value in segment ``[x_i, x_{i+1}]`` with ``t = (x - x_i) / h_i`` is the
    de Boor form

    .. code-block:: text

        s(x) = (1-t) y_i + t y_{i+1}
             + ((1-t)^3 - (1-t)) M_i h_i^2 / 6
             + (t^3      - t)    M_{i+1} h_i^2 / 6

    All operations (including the tridiagonal solve via :func:`jnp.linalg.solve`)
    are jit and grad safe.

    Parameters
    ----------
    x_query : jax.Array shape ``(m,)``
        Query points. Caller is responsible for clipping into the knot range if
        out-of-range extrapolation should be avoided.
    x_knots : jax.Array shape ``(n,)``
        Strictly increasing knot positions, ``n >= 2``.
    y_knots : jax.Array shape ``(n,)``
        Knot values.
    bc_type : str
        ``"natural"`` or ``"clamped"``. Static — same value should be used for
        every call, otherwise JIT recompiles.

    Returns
    -------
    jax.Array shape ``(m,)``
        Spline values at the query points.
    """
    n = x_knots.shape[0]
    if n < 2:
        raise ValueError("cubic spline requires at least 2 knots")
    if bc_type not in ("natural", "clamped"):
        raise ValueError(f"bc_type must be 'natural' or 'clamped', got {bc_type!r}")

    h = jnp.diff(x_knots)  # (n-1,)

    if n == 2:
        # Two-knot natural spline is just linear (M_0 = M_1 = 0).
        # Two-knot clamped spline with zero slope at BOTH endpoints is impossible to
        # satisfy along with interpolating both knot values unless y_0 == y_1; we
        # just fall back to linear here (the user shouldn't be using clamped with 2 knots).
        M = jnp.zeros(2, dtype=y_knots.dtype)
    elif bc_type == "natural":
        n_int = n - 2
        d_diag = 2.0 * (h[:-1] + h[1:])  # (n_int,)
        A = jnp.diag(d_diag)
        if n_int >= 2:
            off = h[1:-1]
            sub_idx = jnp.arange(n_int - 1)
            A = A.at[sub_idx + 1, sub_idx].set(off)
            A = A.at[sub_idx, sub_idx + 1].set(off)
        rhs = 6.0 * (
            (y_knots[2:] - y_knots[1:-1]) / h[1:]
            - (y_knots[1:-1] - y_knots[:-2]) / h[:-1]
        )
        M_inner = jnp.linalg.solve(A, rhs)
        M = jnp.concatenate(
            [jnp.zeros(1, dtype=M_inner.dtype), M_inner, jnp.zeros(1, dtype=M_inner.dtype)]
        )
    else:  # bc_type == "clamped"
        # Full n x n tridiagonal system in M[0..n-1] with zero-slope BC at both ends.
        d_diag = jnp.concatenate(
            [
                jnp.array([2.0 * h[0]], dtype=h.dtype),
                2.0 * (h[:-1] + h[1:]),
                jnp.array([2.0 * h[-1]], dtype=h.dtype),
            ]
        )
        A = jnp.diag(d_diag)
        # Off-diagonals: super-diag is [h[0], h[1], ..., h[n-2]], length n-1
        # Sub-diag: same values [h[0], h[1], ..., h[n-2]]
        sup_idx = jnp.arange(n - 1)
        A = A.at[sup_idx, sup_idx + 1].set(h)
        A = A.at[sup_idx + 1, sup_idx].set(h)
        # RHS: first row = 6 (y_1 - y_0)/h_0; interior = standard; last = -6 (y_{n-1} - y_{n-2})/h_{n-2}
        rhs = jnp.concatenate(
            [
                jnp.array([6.0 * (y_knots[1] - y_knots[0]) / h[0]], dtype=y_knots.dtype),
                6.0
                * (
                    (y_knots[2:] - y_knots[1:-1]) / h[1:]
                    - (y_knots[1:-1] - y_knots[:-2]) / h[:-1]
                ),
                jnp.array(
                    [-6.0 * (y_knots[-1] - y_knots[-2]) / h[-1]], dtype=y_knots.dtype
                ),
            ]
        )
        M = jnp.linalg.solve(A, rhs)

    idx = jnp.clip(jnp.searchsorted(x_knots, x_query, side="right") - 1, 0, n - 2)
    x_lo = x_knots[idx]
    x_hi = x_knots[idx + 1]
    y_lo = y_knots[idx]
    y_hi = y_knots[idx + 1]
    M_lo = M[idx]
    M_hi = M[idx + 1]
    h_seg = x_hi - x_lo
    h2_over_6 = h_seg * h_seg / 6.0

    t = (x_query - x_lo) / h_seg
    one_minus_t = 1.0 - t

    cubic_lo = (one_minus_t**3 - one_minus_t) * M_lo * h2_over_6
    cubic_hi = (t**3 - t) * M_hi * h2_over_6
    return one_minus_t * y_lo + t * y_hi + cubic_lo + cubic_hi


def _natural_cubic_spline_eval(
    x_query: jax.Array, x_knots: jax.Array, y_knots: jax.Array
) -> jax.Array:
    """Thin wrapper for backward compat — calls :func:`_cubic_spline_eval` with
    ``bc_type="natural"``."""
    return _cubic_spline_eval(x_query, x_knots, y_knots, bc_type="natural")

__all__ = [
    "ContinuumPiece",
    "ContinuumMosaic",
    "piece_from_spectrum",
    "mosaic_from_windows",
]

_log = logging.getLogger(__name__)


class ContinuumPiece(eqx.Module):
    """Spline-based continuum piece over a velocity-domain window.

    The piece's observed-frame wavelength domain is computed from
    ``rest_wavelength_aa``, ``z``, and ``velocity_domain_kms``. Inside the domain the
    spline value is returned (minus 1, so it's a deviation); outside the domain
    the deviation is zero.

    Knot positions are parameterized as a monotone-increasing map of
    ``knot_loc_raw`` (with edge-anchoring optional) and knot values via
    :func:`bounded`. The default coefficient range is ``(0.85, 1.15)`` — wide enough
    to absorb continuum drift but tight enough to keep the fit stable.

    The ``bc_type`` static field selects the cubic-spline boundary condition:
    ``"natural"`` (zero second derivative at edges) or ``"clamped"`` (zero first
    derivative at edges, matching the legacy Astropy continuum's default).
    """

    rest_wavelength_aa: float = eqx.field(static=True)
    z: float = eqx.field(static=True)
    velocity_domain_kms: tuple = eqx.field(static=True)
    n_interior_knots: int = eqx.field(static=True)
    degree: int = eqx.field(static=True)
    coef_bounds: tuple = eqx.field(static=True)
    anchor_edges: bool = eqx.field(static=True)

    knot_loc_raw: jax.Array
    knot_coef_raw: jax.Array

    bc_type: str = eqx.field(static=True, default="natural")

    def _domain_aa(self) -> tuple[float, float]:
        lam_c = self.rest_wavelength_aa * (1.0 + self.z)
        lo = lam_c * (1.0 + self.velocity_domain_kms[0] / C_KMS)
        hi = lam_c * (1.0 + self.velocity_domain_kms[1] / C_KMS)
        return lo, hi

    def value_and_window(self, wavelengths_aa: jax.Array):
        """Return ``(spline(λ), in_window)`` — the ABSOLUTE continuum value and the
        domain mask, without ever forming ``spline - 1``.

        This is the numerically safe accessor and the one
        :class:`ContinuumMosaic` composes with. Forming a deviation about 1.0
        destroys the value for continua that are not ≈1: with raw (flux-density)
        data a spline value of ~1.5e-15 becomes ``1.0 + (1.5e-15 - 1.0)``, which
        rounds to a multiple of the spacing of doubles near 1.0 (1.11e-16) — a
        ~7% quantization, and enough to flatten a whole piece since a raw
        continuum can vary by less than one such step across its domain.

        Implementation note: wavelengths are clipped to ``[knot_locs[0],
        knot_locs[-1]]`` before evaluating the spline so out-of-window queries
        don't drive extrapolation; ``in_window`` marks the piece's actual
        observed-frame domain. Both ``jnp.clip`` and the cubic spline are
        grad-safe.
        """
        lo, hi = self._domain_aa()
        knot_locs = monotone_increasing(
            self.knot_loc_raw, lo, hi, anchor_edges=self.anchor_edges
        )
        knot_vals = bounded(self.knot_coef_raw, self.coef_bounds[0], self.coef_bounds[1])
        safe_wave = jnp.clip(wavelengths_aa, knot_locs[0], knot_locs[-1])
        vals = _cubic_spline_eval(safe_wave, knot_locs, knot_vals, bc_type=self.bc_type)
        in_window = (wavelengths_aa >= lo) & (wavelengths_aa <= hi)
        return vals, in_window

    def __call__(self, wavelengths_aa: jax.Array) -> jax.Array:
        """Return the continuum deviation: ``spline(λ) - 1`` inside the domain, 0 outside.

        Kept for backward compatibility. Prefer :meth:`value_and_window`: this
        deviation form is lossy whenever the continuum is not ≈1 (see there).
        """
        vals, in_window = self.value_and_window(wavelengths_aa)
        return jnp.where(in_window, vals - 1.0, 0.0)

    def param_specs(self, *, prefix, select_piece):
        """Free-parameter descriptors for this piece: all knot locations, then all
        knot coefficients. See :mod:`tahr._params`. (Continuum params are not
        freezable, so ``freeze_key`` is None.)

        Location entries are described on the PHYSICAL wavelength axis: each
        spec's value is the knot's CURRENT position (Å) and its bounds are the
        piece domain. The MCMC layer samples the piece's locations jointly as
        an ordered group on that axis and converts to ``knot_loc_raw`` via
        :func:`tahr.bijectors.monotone_increasing_inv`; the LM fit is unchanged
        (it optimizes the raw leaf directly).
        """
        specs = []
        dom_lo, dom_hi = self._domain_aa()
        positions = monotone_increasing(self.knot_loc_raw, dom_lo, dom_hi,
                                        anchor_edges=False)
        for k in range(len(self.knot_loc_raw)):
            specs.append(ParamSpec(
                f"{prefix}_loc{k}", float(positions[k]), float(dom_lo), float(dom_hi),
                uses_log=False, kind="continuum_loc", logical_kind="loc",
                freeze_key=None, select=lambda p: select_piece(p).knot_loc_raw))
        for k in range(len(self.knot_coef_raw)):
            specs.append(ParamSpec(
                f"{prefix}_coef{k}", float(self.knot_coef_raw[k]),
                float(self.coef_bounds[0]), float(self.coef_bounds[1]),
                uses_log=False, kind="continuum_coef", logical_kind="coef",
                freeze_key=None, select=lambda p: select_piece(p).knot_coef_raw))
        return specs


class ContinuumMosaic(eqx.Module):
    """A collection of :class:`ContinuumPiece` objects whose deviations sum additively."""

    pieces: tuple

    def __check_init__(self) -> None:
        _check_piece_overlap(self.pieces)

    def __call__(self, wavelengths_aa: jax.Array) -> jax.Array:
        """``1 + Σ_p (spline_p - 1)·1_dom_p``, evaluated WITHOUT forming any
        deviation about 1.0.

        Algebraically regrouped as ``(1 - Σ_p 1_dom_p) + Σ_p spline_p·1_dom_p``:
        the baseline counter and the spline values are accumulated separately,
        so a pixel covered by exactly one piece returns that piece's spline
        value bit-for-bit instead of a copy quantized to the spacing of doubles
        near 1.0. Identical semantics to the deviation sum (overlapping pieces
        still add), but exact for raw flux-density continua ~1e-15, where the
        old form lost ~15 significant digits. This is the same regrouping
        :func:`tahr.linear_marginal.continuum_affine_parts` uses, so the direct
        forward model and the marginalized design matrix now agree exactly.
        """
        baseline = jnp.ones_like(wavelengths_aa)
        accum = jnp.zeros_like(wavelengths_aa)
        for piece in self.pieces:
            vals, in_window = piece.value_and_window(wavelengths_aa)
            mask = in_window.astype(wavelengths_aa.dtype)
            baseline = baseline - mask
            accum = accum + jnp.where(in_window, vals, 0.0)
        return baseline + accum

    def param_specs(self, *, select_mosaic, piece_offset: int = 0):
        """Concatenate each piece's param specs in piece order. See :mod:`tahr._params`.

        ``piece_offset`` numbers the pieces globally (``continuum_{piece_offset+pi}``)
        when several mosaics share one parameter vector (:class:`tahr.JointPipeline`);
        0 reproduces the single-dataset names exactly."""
        specs = []
        for pi, piece in enumerate(self.pieces):
            specs += piece.param_specs(
                prefix=f"continuum_{piece_offset + pi}",
                select_piece=lambda p, j=pi: select_mosaic(p).pieces[j])
        return specs


def _check_piece_overlap(pieces: Sequence[ContinuumPiece]) -> None:
    """Warn (don't raise) if any two pieces' observed-frame domains overlap."""
    domains = [p._domain_aa() for p in pieces]
    n = len(domains)
    for i in range(n):
        for j in range(i + 1, n):
            lo_i, hi_i = domains[i]
            lo_j, hi_j = domains[j]
            if hi_i > lo_j and hi_j > lo_i:
                warnings.warn(
                    f"ContinuumPiece {i} and {j} overlap in observed wavelength "
                    f"({lo_i:.2f}-{hi_i:.2f} Å vs {lo_j:.2f}-{hi_j:.2f} Å). "
                    f"Their deviations will sum.",
                    stacklevel=3,
                )


def piece_from_spectrum(
    spectrum,
    *,
    rest_wavelength_aa: float,
    z: float,
    velocity_domain_kms: tuple[float, float],
    n_interior_knots: int,
    coef_bounds: tuple[float, float] = (0.85, 1.15),
    anchor_edges: bool = True,
    degree: int = 3,
    init: str = "local_upper",
    init_window_kms: float = 100.0,
    init_fallback: float = 0.999,
    init_upper_percentile: float = 90.0,
    bc_type: str = "natural",
) -> ContinuumPiece:
    """Build a :class:`ContinuumPiece` whose knot values are initialized from local
    flux medians around each knot's nominal wavelength.

    The spline is a natural cubic. Because every knot of a cubic spline influences
    the entire curve, a single bad knot init can drag the whole spline to the bound
    under LM. For real data with strong absorption near a knot,
    ``init="local_median"`` may be contaminated by line cores; ``init="unity"`` is
    a safer default in that case.

    Parameters
    ----------
    spectrum : :class:`tahr.Spectrum`
        Used only to read flux for init; not stored.
    rest_wavelength_aa, z : float
        Defines the piece's observed-frame center via ``λ_c = rest * (1 + z)``.
    velocity_domain_kms : (float, float)
        ``(v_min, v_max)`` in km/s around ``λ_c``. ``v_min < 0 < v_max`` typically.
        For cubic splines, the domain should be roughly matched to the fit mask —
        a spline whose domain extends much beyond the data-constrained region is
        under-determined and the knot values can drift to the bounds.
    n_interior_knots : int
        Number of fitted knot positions inside the domain. ``knot_loc_raw`` has
        length ``n_interior_knots + 1`` (one gap per interior knot, see
        :func:`tahr.bijectors.monotone_increasing`).
    coef_bounds : (float, float), default (0.85, 1.15)
        Bounds on knot continuum values (multiplicative; 1.0 = no deviation).
    anchor_edges : bool, default True
        If True, the spline domain endpoints are added at ``λ_lo`` and ``λ_hi`` with
        their own fittable values; the total spline knot vector has length
        ``n_interior_knots + 2``.
    init : str
        ``"local_upper"`` (default) initializes each knot value from the
        ``init_upper_percentile``-th percentile of flux in a local window — i.e. the
        upper-envelope of flux, biased toward continuum even when most window
        pixels are absorbed. ``"local_median"`` uses the in-window median and
        ``"local_mean"`` the in-window mean (both work for lightly-absorbed spectra
        but bias low when a knot sits near a strong line). ``"unity"`` initializes all
        knots to 1.0, ``"constant"`` all knots to ``init_fallback``. For raw
        (un-normalized) flux, the local-* options seed the knots at the actual flux
        level — see :func:`mosaic_from_windows` with ``scale="local"``. At low S/N
        per pixel the percentile and the median are set by the noise, not the
        continuum (see ``level`` there), and ``"constant"`` at a mean level is the
        unbiased seed.
    init_window_kms : float
        Half-width of the local-init window in velocity.
    init_fallback : float
        Value used when no spectrum pixels fall inside the local window, and the
        seed of every knot for ``init="constant"``. Default slightly below 1 so the
        fit has signal to grab.
    init_upper_percentile : float
        For ``init="local_upper"``: percentile of in-window flux used as the knot
        init. 90 is a good default — robust to absorption covering up to ~half the
        window pixels.
    """
    lam_c = rest_wavelength_aa * (1.0 + z)
    v_min, v_max = velocity_domain_kms
    lo = lam_c * (1.0 + v_min / C_KMS)
    hi = lam_c * (1.0 + v_max / C_KMS)

    # Nominal knot positions: uniform in velocity space within the domain.
    if anchor_edges:
        # n_interior_knots interior + 2 anchors = total n_interior_knots + 2 knot values
        n_total = n_interior_knots + 2
        v_nominal = np.linspace(v_min, v_max, n_total)
    else:
        # n_interior_knots interior, no anchors
        n_total = n_interior_knots
        v_nominal = np.linspace(v_min, v_max, n_total + 2)[1:-1]
    lam_nominal = lam_c * (1.0 + v_nominal / C_KMS)

    # knot_loc_raw length matches the number of interior knots exactly — see
    # bijectors.monotone_increasing.
    knot_loc_raw = np.zeros(n_interior_knots, dtype=np.float64)

    # Knot value init.
    if init == "unity":
        coef_init = np.ones(n_total, dtype=np.float64)
    elif init == "constant":
        # box-relative margin: an absolute 1e-6 exceeds a raw flux-density box (~1e-15)
        eps = 1e-6 * (coef_bounds[1] - coef_bounds[0])
        val = max(coef_bounds[0] + eps, min(coef_bounds[1] - eps, float(init_fallback)))
        coef_init = np.full(n_total, val, dtype=np.float64)
    elif init in ("local_upper", "local_median", "local_mean"):
        coef_init = np.full(n_total, init_fallback, dtype=np.float64)
        for i, lam in enumerate(lam_nominal):
            window = init_window_kms / C_KMS * lam
            in_window = (spectrum.wave_aa >= lam - window) & (spectrum.wave_aa <= lam + window)
            if in_window.any():
                if init == "local_upper":
                    val = float(np.percentile(spectrum.flux[in_window], init_upper_percentile))
                elif init == "local_median":
                    val = float(np.median(spectrum.flux[in_window]))
                else:  # local_mean
                    val = float(np.mean(spectrum.flux[in_window]))
                val = max(coef_bounds[0] + 1e-6, min(coef_bounds[1] - 1e-6, val))
                coef_init[i] = val
    else:
        raise ValueError(f"unknown init {init!r}")

    coef_lo = np.full(n_total, coef_bounds[0], dtype=np.float64)
    coef_hi = np.full(n_total, coef_bounds[1], dtype=np.float64)
    knot_coef_raw = bounded_inv(coef_init, coef_lo, coef_hi)

    return ContinuumPiece(
        rest_wavelength_aa=float(rest_wavelength_aa),
        z=float(z),
        velocity_domain_kms=(float(v_min), float(v_max)),
        n_interior_knots=int(n_interior_knots),
        degree=int(degree),
        coef_bounds=(float(coef_bounds[0]), float(coef_bounds[1])),
        anchor_edges=bool(anchor_edges),
        knot_loc_raw=jnp.asarray(knot_loc_raw),
        knot_coef_raw=jnp.asarray(knot_coef_raw),
        bc_type=str(bc_type),
    )


def _per_line(value, tempname: str, what: str):
    """Resolve a scalar-or-mapping per-line setting for one line.

    A mapping may name a ``"default"``; without one, a line it does not cover is an
    error rather than a silent fallback, because the failure mode otherwise is a
    continuum piece that quietly carries the library default instead of the one the
    caller thought they set.
    """
    if not isinstance(value, Mapping):
        return value
    # ``value`` has canonical keys (mosaic_from_windows canonicalises it) and so does
    # ``tempname`` (LineWindowSet stores canonical names).
    if tempname in value:
        return value[tempname]
    if "default" in value:
        return value["default"]
    raise KeyError(
        f"{what} mapping covers {sorted(k for k in value)} but not {tempname!r}; "
        f'add it, or add a "default" key')


def _widest(boxes):
    """The union of several (lo, hi) coefficient boxes."""
    los, his = zip(*((float(lo), float(hi)) for lo, hi in boxes))
    return (min(los), max(his))


def _level_pixels(spectrum, windows, core_kms, catalog) -> np.ndarray:
    """Pixels the out-of-core mean level may use: usable (finite flux, finite σ > 0 —
    the pixels the fit weights — and ``spectrum.mask``), outside every window's line
    core, and outside the gaps between a window's velocity ranges (contamination
    masks)."""
    wave = spectrum.wave_aa
    ok = np.isfinite(spectrum.flux) & np.isfinite(spectrum.sigma) & (spectrum.sigma > 0)
    if spectrum.mask is not None:
        ok &= spectrum.mask
    for w in windows.windows:
        lam_obs = float(catalog.lookup(w.tempname).lam0_aa) * (1.0 + w.z)

        def _band(v_lo, v_hi):
            return ((wave >= lam_obs * (1.0 + v_lo / C_KMS))
                    & (wave <= lam_obs * (1.0 + v_hi / C_KMS)))

        core = _per_line(core_kms, w.tempname, "level_core_kms")
        c_lo, c_hi = ((-float(core), float(core)) if np.ndim(core) == 0
                      else (float(core[0]), float(core[1])))
        ok &= ~_band(c_lo, c_hi)
        in_ranges = np.zeros_like(ok)
        for v_lo, v_hi in w.velocity_ranges_kms:
            in_ranges |= _band(v_lo, v_hi)
        envelope = _band(min(r[0] for r in w.velocity_ranges_kms),
                         max(r[1] for r in w.velocity_ranges_kms))
        ok &= ~(envelope & ~in_ranges)
    return ok


def _piece_level(spectrum, in_domain, level_pixels, level, auto_snr, lo_aa, hi_aa):
    """``(f_ref, used)`` for one ``scale="local"`` piece; ``used`` is ``"p90"`` or
    ``"mean"`` (see ``level`` in :func:`mosaic_from_windows`)."""
    flux = spectrum.flux
    p90 = float(np.percentile(flux[in_domain], 90.0)) if np.any(in_domain) else 1.0
    if level == "p90":
        return p90, "p90"
    use = in_domain & level_pixels
    where = f"continuum piece {lo_aa:.2f}-{hi_aa:.2f} Å"
    if not np.any(use):
        if level == "mean":
            raise ValueError(
                f"{where}: no usable pixel outside the line cores for level='mean'; "
                f"narrow level_core_kms or widen the domain")
        warnings.warn(f"{where}: no usable pixel outside the line cores; "
                      f"level='auto' falls back to the 90th percentile", stacklevel=3)
        return p90, "p90"
    snr = float(np.median(flux[use] / spectrum.sigma[use]))
    if level == "auto" and snr >= auto_snr:
        return p90, "p90"
    f_ref = float(np.mean(flux[use]))
    if not f_ref > 0.0:
        raise ValueError(
            f"{where}: out-of-core mean flux {f_ref:.3e} over {int(use.sum())} pixels "
            f"is not positive, so no (lo, hi)·f_ref box exists")
    _log.info("%s: level=mean %.4e over %d px (median S/N %.2f/px; the 90th "
              "percentile would give %.4e, x%.2f)", where, f_ref, int(use.sum()), snr,
              p90, p90 / f_ref)
    return f_ref, "mean"


def mosaic_from_windows(
    spectrum,
    windows,
    *,
    n_interior_knots: int | Mapping[str, int] = 3,
    scale: str = "unity",
    coef_rel_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (0.7, 1.3),
    init: str | None = None,
    level: str = "p90",
    level_core_kms: float | tuple[float, float] | Mapping = 150.0,
    level_auto_snr: float = 5.0,
    velocity_domain_kms: tuple[float, float] | None = None,
    domain_pad_kms: float = 150.0,
    bc_type: str = "natural",
    anchor_edges: bool = True,
    catalog=None,
) -> ContinuumMosaic:
    """Build a :class:`ContinuumMosaic` with one spline piece per line cluster in
    ``windows`` — the easy way to fit the continuum jointly with the lines.

    Each :class:`~tahr.LineWindow` contributes its observed-frame velocity envelope;
    lines whose (padded) envelopes overlap are merged into a single piece so close
    doublets share one continuum (no double-counting). ``n_interior_knots`` is the
    number of nodes; ``bc_type`` (``"natural"``/``"clamped"``) the spline boundary
    condition.

    Parameters
    ----------
    spectrum : :class:`tahr.Spectrum`
        Read only to seed knot values from local flux.
    windows : :class:`tahr.LineWindowSet`
        The lines that should carry a fitted continuum. For a joint fit where only some
        data is un-normalized, pass *only* those windows (e.g. just the MIKE windows);
        the rest of the spectrum keeps the mosaic baseline of 1.0.
    n_interior_knots : int or {tempname: int}, default 3
        Number of fitted interior knots per piece. A dict sets it per line (the max
        over a merged cluster is used); it may carry a ``"default"`` key for every
        line it does not name, and raises naming the line if it cannot resolve one.
    scale : {"unity", "local"}, default "unity"
        ``"unity"`` — knots near 1.0 with ``coef_bounds = coef_rel_bounds`` literally;
        for already-normalized data. ``"local"`` — for **raw, un-normalized** data: each
        piece's local flux level ``f_ref`` (see ``level``) sets
        ``coef_bounds = (coef_rel_bounds[0]·f_ref, coef_rel_bounds[1]·f_ref)`` and seeds
        the knots at the local flux, so the in-window continuum reaches the absolute
        flux level (the spline's ``−1``/mosaic ``+1`` cancel in-window). The box
        centre is also where :class:`tahr.ContinuumPrior` centres its Gaussian.
    coef_rel_bounds : (float, float) or {tempname: (float, float)}, default (0.7, 1.3)
        Multiplicative tolerance about the level (``scale="local"``) or the literal knot
        bounds about 1.0 (``scale="unity"``). A dict sets it per line, with the same
        ``"default"`` key convention as ``n_interior_knots``; over a merged cluster the
        WIDEST named box wins, since a piece spans all of its lines and the tighter box
        would silently constrain the other one. Per-line boxes are what let a window
        whose up-front normalization is known to be wrong carry real freedom while the
        clean windows next to it stay tight.
    init : str, optional
        Knot seeding strategy, passed to :func:`piece_from_spectrum`
        (``"local_upper"``/``"local_median"``/``"local_mean"``/``"unity"``/
        ``"constant"``). Default: ``"local_upper"``, except ``"constant"`` at
        ``f_ref`` for a piece whose level is the mean — the local percentile seeds
        carry the same noise bias as the 90th-percentile level.
    level : {"p90", "mean", "auto"}, default "p90"
        How ``scale="local"`` sets ``f_ref`` (ignored for ``scale="unity"``).
        ``"p90"`` — the 90th percentile of all flux in the domain: an upper
        envelope, robust to absorption over up to ~half the pixels, and right at
        high S/N, but at photon-starved S/N it is set by the noise (on Gaussian
        continuum noise it sits ~1.28/(S/N) high; at ~1 count/px with zero-count
        pixels it was 1.8-4x the level on FUSE LiF data, so the (0.7, 1.3) box
        excluded the continuum). A median is no fix: with many zero-count pixels
        it was 25-33% LOW on the same data. ``"mean"`` — the mean flux over usable
        pixels (finite flux, finite σ > 0, ``spectrum.mask``) outside every window's
        line core (``level_core_kms``) and outside the gaps between a window's
        velocity ranges: unbiased at any count rate, but pulled low by any
        absorption the core mask misses (broad or offset components, interlopers).
        ``"auto"`` — ``"mean"`` where the median S/N per pixel of those pixels is
        below ``level_auto_snr``, else ``"p90"``. A pixel whose σ is 0 or
        non-finite is dropped, so if a product gives zero-count pixels σ = 0 the
        mean is biased high (as is the fit): give them a positive σ upstream.
    level_core_kms : float, (float, float) or {tempname: ...}, default 150.0
        Line-core exclusion for the mean level: ±value, or a (v_lo, v_hi) range,
        about each window's line centre (``"default"`` key as for
        ``n_interior_knots``). Widen it for broad or offset systems.
    level_auto_snr : float, default 5.0
        Median S/N per pixel below which ``level="auto"`` takes the mean.
    velocity_domain_kms : (float, float), optional
        Override the per-piece velocity domain. Default: each window's velocity envelope
        widened by ``domain_pad_kms`` on each side.
    domain_pad_kms : float, default 150.0
        Padding added beyond each window so the continuum stays at the correct scale
        across every window pixel's LSF convolution reach (a piece returns 1.0 outside
        its domain). For raw data the padded wings are absorption-free continuum, so the
        extra knots stay well-anchored.
    bc_type, anchor_edges, catalog
        As in :func:`piece_from_spectrum`.
    """
    if scale not in ("unity", "local"):
        raise ValueError(f"scale must be 'unity' or 'local', got {scale!r}")
    if level not in ("p90", "mean", "auto"):
        raise ValueError(f"level must be 'p90', 'mean' or 'auto', got {level!r}")
    if catalog is None:
        from .atomic import CATALOG as catalog
    # Per-line mappings may name lines by alias; windows carry canonical names.
    if isinstance(n_interior_knots, Mapping):
        n_interior_knots = catalog.canonical_keys(n_interior_knots, "n_interior_knots")
    if isinstance(coef_rel_bounds, Mapping):
        coef_rel_bounds = catalog.canonical_keys(coef_rel_bounds, "coef_rel_bounds")
    if isinstance(level_core_kms, Mapping):
        level_core_kms = catalog.canonical_keys(level_core_kms, "level_core_kms")
    level_pixels = (_level_pixels(spectrum, windows, level_core_kms, catalog)
                    if scale == "local" and level != "p90" else None)

    # Per-window observed-frame domain [obs_lo, obs_hi].
    items: list[tuple[float, float, object]] = []
    for w in windows.windows:
        lam_obs = float(catalog.lookup(w.tempname).lam0_aa) * (1.0 + w.z)
        if velocity_domain_kms is not None:
            vlo, vhi = float(velocity_domain_kms[0]), float(velocity_domain_kms[1])
        else:
            vlo = min(r[0] for r in w.velocity_ranges_kms) - domain_pad_kms
            vhi = max(r[1] for r in w.velocity_ranges_kms) + domain_pad_kms
        items.append((lam_obs * (1.0 + vlo / C_KMS), lam_obs * (1.0 + vhi / C_KMS), w))
    if not items:
        return ContinuumMosaic(pieces=())
    items.sort(key=lambda it: it[0])

    # Merge overlapping observed-frame domains into clusters → one piece each.
    clusters: list[dict] = []
    for obs_lo, obs_hi, w in items:
        if clusters and obs_lo <= clusters[-1]["hi"]:
            clusters[-1]["lo"] = min(clusters[-1]["lo"], obs_lo)
            clusters[-1]["hi"] = max(clusters[-1]["hi"], obs_hi)
            clusters[-1]["ws"].append(w)
        else:
            clusters.append({"lo": obs_lo, "hi": obs_hi, "ws": [w]})

    pieces = []
    for cl in clusters:
        lo_aa, hi_aa = cl["lo"], cl["hi"]
        z = cl["ws"][0].z
        lam_c = 0.5 * (lo_aa + hi_aa)
        rest = lam_c / (1.0 + z)
        vmin = (lo_aa / lam_c - 1.0) * C_KMS
        vmax = (hi_aa / lam_c - 1.0) * C_KMS

        k = max(int(_per_line(n_interior_knots, w.tempname, "n_interior_knots"))
                for w in cl["ws"])
        rel = _widest(_per_line(coef_rel_bounds, w.tempname, "coef_rel_bounds")
                      for w in cl["ws"])

        used = None
        if scale == "local":
            m = (spectrum.wave_aa >= lo_aa) & (spectrum.wave_aa <= hi_aa)
            f_ref, used = _piece_level(spectrum, m, level_pixels, level, level_auto_snr,
                                       lo_aa, hi_aa)
            cb = (rel[0] * f_ref, rel[1] * f_ref)
            fb = f_ref
        else:
            cb = (float(rel[0]), float(rel[1]))
            fb = 0.999

        piece_init = init
        if piece_init is None:
            piece_init = "constant" if used == "mean" else "local_upper"
        elif used == "mean" and piece_init in ("local_upper", "local_median"):
            warnings.warn(
                f"continuum piece {lo_aa:.2f}-{hi_aa:.2f} Å: the level is the out-of-core "
                f"mean, but init={piece_init!r} seeds the knots from a raw-flux "
                f"percentile, which is noise-biased at low S/N; omit init to seed at the level",
                stacklevel=2)

        pieces.append(
            piece_from_spectrum(
                spectrum,
                rest_wavelength_aa=rest,
                z=z,
                velocity_domain_kms=(vmin, vmax),
                n_interior_knots=k,
                coef_bounds=cb,
                anchor_edges=anchor_edges,
                init=piece_init,
                init_fallback=fb,
                bc_type=bc_type,
            )
        )

    return ContinuumMosaic(pieces=tuple(pieces))

