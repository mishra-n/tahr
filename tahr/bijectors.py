"""Bijectors mapping unconstrained reals to physically valid parameter values.

The only user-facing bijector is :func:`bounded`. ``softplus``/``softplus_inv`` are
internal helpers used by :func:`monotone_increasing` for strictly positive knot
spacings.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = [
    "bounded",
    "bounded_inv",
    "log_bounded",
    "log_bounded_inv",
    "monotone_increasing",
    "monotone_increasing_inv",
]


def bounded(x: jax.Array | float, lo: float, hi: float) -> jax.Array:
    """Map ``x`` from ℝ to (``lo``, ``hi``) via the logistic sigmoid.

    Parameters
    ----------
    x : array
        Unconstrained parameter(s).
    lo, hi : float
        Lower and upper bounds of the output interval.

    Returns
    -------
    array
        ``lo + (hi - lo) * sigmoid(x)``, strictly in ``(lo, hi)``.
    """
    return lo + (hi - lo) * jax.nn.sigmoid(x)


def bounded_inv(y: jax.Array | float, lo: float, hi: float) -> jax.Array:
    """Inverse of :func:`bounded`. Used at construction time only.

    Clips ``(y - lo) / (hi - lo)`` to ``[1e-9, 1 - 1e-9]`` to avoid ``log(0)``.
    """
    p = (jnp.asarray(y) - lo) / (hi - lo)
    p = jnp.clip(p, 1e-9, 1.0 - 1e-9)
    return jnp.log(p / (1.0 - p))


def log_bounded(x: jax.Array | float, lo: float, hi: float) -> jax.Array:
    """Map ``x`` from ℝ to ``(lo, hi)`` via a sigmoid in **log-space**.

    Defined as::

        log(N) = log(lo) + (log(hi) - log(lo)) * sigmoid(x)

    For a parameter that spans many decades (column density 1e12–1e19, temperature
    10–1e8 K, etc.) this is the natural reparameterization: ``x`` has uniform
    sensitivity in ``log(N)`` throughout the box, with sharp soft-box edges only
    in the last ~2 raw units near each bound. Compared to linear :func:`bounded`
    on a wide box, this concentrates the bulk of the dynamic range into
    ``x ∈ [-3, +3]`` rather than stretching it asymmetrically across raw ≪ 0.

    Parameters
    ----------
    x : array
        Unconstrained parameter(s).
    lo, hi : float
        Lower and upper bounds of the output interval. Both must be strictly
        positive (since we take logs).

    Returns
    -------
    array
        Strictly in ``(lo, hi)``, log-uniformly spaced as a function of ``x``.
    """
    log_lo = jnp.log(lo)
    log_hi = jnp.log(hi)
    return jnp.exp(log_lo + (log_hi - log_lo) * jax.nn.sigmoid(x))


def log_bounded_inv(y: jax.Array | float, lo: float, hi: float) -> jax.Array:
    """Inverse of :func:`log_bounded`. Used at construction time only."""
    log_lo = jnp.log(lo)
    log_hi = jnp.log(hi)
    p = (jnp.log(jnp.asarray(y)) - log_lo) / (log_hi - log_lo)
    p = jnp.clip(p, 1e-9, 1.0 - 1e-9)
    return jnp.log(p / (1.0 - p))


def _softplus(x: jax.Array) -> jax.Array:
    return jax.nn.softplus(x)


def _softplus_inv(y: jax.Array) -> jax.Array:
    y = jnp.asarray(y)
    return jnp.where(y > 20.0, y, jnp.log(jnp.expm1(jnp.clip(y, 1e-12, None))))


def monotone_increasing_inv(
    positions: jax.Array,
    lo: float,
    hi: float,
) -> jax.Array:
    """Exact inverse of :func:`monotone_increasing` (interior positions → raw).

    Closed form from the fixed unit tail gap: with normalized fractions
    ``f_i = (p_i − lo)/(hi − lo)`` (``f_0 = 0``), the total is
    ``T = 1/(1 − f_n)`` and each softplus'd gap is
    ``g_i = (f_i − f_{i−1})·T``, so ``raw_i = softplus⁻¹(g_i − 1e-6)``.

    Gaps are clipped at the forward map's ``1e-6`` epsilon before inversion
    (mirroring :func:`bounded_inv`'s clipping), so near-degenerate input
    spacings stay finite; everywhere else the round trip is exact to float
    precision. Used by the MCMC layer to convert sampled PHYSICAL knot
    positions (an ordered group on the piece domain) into the pipeline's
    internal ``knot_loc_raw``.
    """
    p = jnp.asarray(positions)
    f = (p - lo) / (hi - lo)
    f = jnp.clip(f, 1e-12, 1.0 - 1e-9)
    prev = jnp.concatenate([jnp.zeros((1,), dtype=f.dtype), f[:-1]])
    total = 1.0 / (1.0 - f[-1])
    gaps = (f - prev) * total
    return _softplus_inv(jnp.clip(gaps - 1e-6, 1e-12, None))


def monotone_increasing(
    raw: jax.Array,
    lo: float,
    hi: float,
    anchor_edges: bool = False,
) -> jax.Array:
    """Map ``raw`` of length ``n`` to ``n`` strictly increasing positions in ``(lo, hi)``.

    Each entry of ``raw`` is softplus'd to produce a positive spacing; one extra
    unit-sized spacing is appended at the end and the full vector is cumulatively
    summed and rescaled to span ``(lo, hi)``. The appended unit gap pins down the
    parameterization's scale so ``raw`` has no redundant degrees of freedom — ``n``
    raw parameters produce exactly ``n`` interior positions. (An older version of
    this function took length ``n + 1`` raw; the parameterization had one
    redundant scaling direction that LM could exploit but that did not change the
    output. The current version drops that redundancy.)

    Parameters
    ----------
    raw : array of shape ``(n,)``
        Unconstrained spacings.
    lo, hi : float
        Output interval bounds (exclusive when ``anchor_edges=False``, inclusive when
        ``anchor_edges=True``).
    anchor_edges : bool, default False
        If True, prepend ``lo`` and append ``hi`` to the returned vector, giving a
        length of ``n + 2``. If False, returns the ``n`` interior positions.

    Returns
    -------
    array
        Strictly increasing positions. Length ``n`` if ``anchor_edges=False`` else
        ``n + 2``.
    """
    interior_gaps = _softplus(raw) + 1e-6
    tail = jnp.ones((1,), dtype=interior_gaps.dtype)  # fixed unit gap kills scale redundancy
    gaps = jnp.concatenate([interior_gaps, tail])
    cumulative = jnp.cumsum(gaps)
    total = cumulative[-1]
    interior = lo + (hi - lo) * cumulative[:-1] / total
    if anchor_edges:
        return jnp.concatenate(
            [jnp.array([lo], dtype=interior.dtype), interior, jnp.array([hi], dtype=interior.dtype)]
        )
    return interior
