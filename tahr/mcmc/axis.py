"""Sampling-axis transforms for the MCMC layer.

Three spaces:
  - **physical**: the parameter's natural units (N in cm^-2, v in km/s, ...).
  - **axis** (the "sampling axis"): ``log10(physical)`` for log params (N, T),
    physical otherwise. This is the natural axis for flat/Jeffreys priors and
    for corner plots.
  - **y** (unconstrained ℝ): a sigmoid map onto the axis box ``[lo_axis, hi_axis]``;
    this is the space the ensemble sampler walks. The sigmoid "box" makes the
    bounds smooth (no rejection at edges) and gradient-compatible.

``raw`` is the pipeline's *internal* bijector pre-image (used by the forward
model); axis<->raw conversion goes through ``tahr.bijectors``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..bijectors import bounded, bounded_inv, log_bounded, log_bounded_inv

__all__ = [
    "physical_bounds_to_axis", "axis_to_raw", "raw_to_axis",
    "y_to_x", "x_to_y", "log_jacobian_y_to_x",
]


def physical_bounds_to_axis(lo_phys, hi_phys, uses_log):
    """Map physical bounds to the sampling axis (log10 for uses_log params)."""
    lo_phys = np.asarray(lo_phys, float)
    hi_phys = np.asarray(hi_phys, float)
    uses_log = np.asarray(uses_log, bool)
    safe_lo = np.where(uses_log, np.where(lo_phys > 0, lo_phys, 1.0), 1.0)
    safe_hi = np.where(uses_log, np.where(hi_phys > 0, hi_phys, 1.0), 1.0)
    lo_axis = np.where(uses_log, np.log10(safe_lo), lo_phys)
    hi_axis = np.where(uses_log, np.log10(safe_hi), hi_phys)
    return lo_axis, hi_axis


def axis_to_raw(x_axis, lo_phys, hi_phys, uses_log):
    """Axis value -> pipeline raw (bijector pre-image), elementwise via lax.cond."""
    def per(xi, lp, hp, ul):
        return jax.lax.cond(
            ul,
            lambda: log_bounded_inv(10.0 ** xi, lp, hp),
            lambda: bounded_inv(xi, lp, hp),
        )
    return jax.vmap(per)(x_axis, jnp.asarray(lo_phys), jnp.asarray(hi_phys), jnp.asarray(uses_log))


def raw_to_axis(raw, lo_phys, hi_phys, uses_log):
    """Pipeline raw -> axis value (numpy; used for init from a fitted pipeline)."""
    raw = np.asarray(raw)
    lo_phys = np.asarray(lo_phys, float)
    hi_phys = np.asarray(hi_phys, float)
    uses_log = np.asarray(uses_log, bool)
    out = np.empty(raw.shape, float)
    for i in range(raw.shape[-1]):
        if uses_log[i]:
            out[..., i] = np.log10(np.asarray(log_bounded(jnp.asarray(raw[..., i]), lo_phys[i], hi_phys[i])))
        else:
            out[..., i] = np.asarray(bounded(jnp.asarray(raw[..., i]), lo_phys[i], hi_phys[i]))
    return out


# --- y (unconstrained) <-> x (axis) sigmoid box ---------------------------------

def y_to_x(y, lo_axis, hi_axis):
    """Unconstrained ``y`` -> axis value in ``(lo_axis, hi_axis)`` via a sigmoid."""
    return lo_axis + (hi_axis - lo_axis) * jax.scipy.special.expit(y)


def x_to_y(x, lo_axis, hi_axis):
    """Inverse of :func:`y_to_x` (the box fraction is clipped to ``[1e-12, 1 - 1e-12]``)."""
    u = jnp.clip((x - lo_axis) / (hi_axis - lo_axis), 1e-12, 1 - 1e-12)
    return jnp.log(u / (1 - u))


def log_jacobian_y_to_x(y, lo_axis, hi_axis):
    """log|dx/dy| summed over coords (keeps the implied prior flat on the axis)."""
    sig = jax.scipy.special.expit(y)
    return jnp.sum(jnp.log(hi_axis - lo_axis) + jnp.log(sig) + jnp.log1p(-sig))
