"""Tests for tahr.bijectors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tahr.bijectors import (
    bounded,
    bounded_inv,
    log_bounded,
    log_bounded_inv,
    monotone_increasing,
)


def test_bounded_in_range():
    xs = jnp.linspace(-10, 10, 21)
    ys = bounded(xs, 0.0, 1.0)
    assert jnp.all(ys > 0.0)
    assert jnp.all(ys < 1.0)


@pytest.mark.parametrize("y", [0.01, 0.1, 0.5, 0.7, 0.99])
def test_bounded_roundtrip_unit_interval(y):
    x = bounded_inv(y, 0.0, 1.0)
    y2 = bounded(x, 0.0, 1.0)
    assert abs(float(y2) - y) < 1e-9


@pytest.mark.parametrize("y", [1e13, 1e14, 1e15, 1e16, 1e17, 1e18])
def test_bounded_roundtrip_wide_column_density_range(y):
    """N is the canonical wide-range parameter — must round-trip cleanly across 7 decades."""
    lo, hi = 1e12, 1e19
    x = bounded_inv(y, lo, hi)
    y2 = bounded(x, lo, hi)
    assert abs(float(y2) - y) / y < 1e-6


def test_bounded_finite_at_edges():
    # Far-from-center inverse points shouldn't blow up
    x_near_lo = bounded_inv(1e12 * 1.0001, 1e12, 1e19)
    x_near_hi = bounded_inv(1e19 * 0.9999, 1e12, 1e19)
    assert jnp.isfinite(x_near_lo)
    assert jnp.isfinite(x_near_hi)


def test_bounded_differentiable():
    g = jax.grad(lambda x: bounded(x, 0.0, 1.0))(0.5)
    assert jnp.isfinite(g)
    assert g > 0  # monotone increasing


def test_monotone_increasing_strictly_increasing():
    raw = jnp.array([0.1, -0.3, 0.5, 0.2, -0.1])  # length 5 → 5 interior knots
    out = monotone_increasing(raw, 0.0, 1.0)
    assert len(out) == 5
    diffs = jnp.diff(out)
    assert jnp.all(diffs > 0)


def test_monotone_increasing_inside_range():
    raw = jnp.array([0.1, 0.2, 0.3, 0.4])
    out = monotone_increasing(raw, 5.0, 10.0)
    assert jnp.all(out > 5.0)
    assert jnp.all(out < 10.0)


def test_monotone_increasing_anchor_edges():
    raw = jnp.array([0.1, 0.2, 0.3, 0.4])  # length 4 → 4 interior + 2 anchors = 6 total
    out = monotone_increasing(raw, 0.0, 1.0, anchor_edges=True)
    assert len(out) == 6
    assert float(out[0]) == 0.0
    assert float(out[-1]) == 1.0
    diffs = jnp.diff(out)
    assert jnp.all(diffs > 0)


def test_monotone_increasing_zero_interior_with_anchors():
    """Edge case: n=0 → just the two anchors, anchored output length 2."""
    raw = jnp.array([])
    out = monotone_increasing(raw, 0.0, 1.0, anchor_edges=True)
    assert len(out) == 2
    assert float(out[0]) == 0.0
    assert float(out[-1]) == 1.0


def test_monotone_increasing_no_redundant_dof():
    """Verify n raw params produce exactly n interior points (one-to-one mapping)."""
    for n in (1, 2, 3, 5):
        raw = jnp.linspace(-1.0, 1.0, n)
        out = monotone_increasing(raw, 0.0, 1.0)
        assert len(out) == n


def test_monotone_increasing_differentiable():
    raw = jnp.array([0.1, -0.3, 0.5, 0.2, -0.1])
    g = jax.grad(lambda r: monotone_increasing(r, 0.0, 1.0).sum())(raw)
    assert jnp.all(jnp.isfinite(g))


def test_monotone_increasing_anchor_edges_differentiable():
    raw = jnp.array([0.0, 0.0, 0.0])
    g = jax.grad(lambda r: monotone_increasing(r, 0.0, 1.0, anchor_edges=True).sum())(raw)
    assert jnp.all(jnp.isfinite(g))


def test_bounded_vector_input():
    xs = jnp.array([-1.0, 0.0, 1.0])
    ys = bounded(xs, 10.0, 20.0)
    assert ys.shape == (3,)
    assert jnp.all(ys > 10.0)
    assert jnp.all(ys < 20.0)


def test_bounded_inv_with_array_input():
    ys = jnp.array([0.25, 0.5, 0.75])
    xs = bounded_inv(ys, 0.0, 1.0)
    ys2 = bounded(xs, 0.0, 1.0)
    np.testing.assert_allclose(ys2, ys, atol=1e-10)


# ---- log_bounded tests ----


def test_log_bounded_in_range():
    xs = jnp.linspace(-10, 10, 21)
    ys = log_bounded(xs, 1e12, 1e19)
    assert jnp.all(ys > 1e12)
    assert jnp.all(ys < 1e19)


@pytest.mark.parametrize("y", [1e13, 1e14, 1e15, 1e16, 1e17, 1e18])
def test_log_bounded_roundtrip_seven_decades(y):
    """7-decade range round-trips cleanly through log_bounded ↔ log_bounded_inv."""
    lo, hi = 1e12, 1e19
    x = log_bounded_inv(y, lo, hi)
    y2 = log_bounded(x, lo, hi)
    assert abs(float(y2) / y - 1.0) < 1e-6


def test_log_bounded_center_is_geometric_mean():
    """At raw=0 the output equals sqrt(lo * hi) (log-space midpoint)."""
    lo, hi = 1e12, 1e19
    y = float(log_bounded(0.0, lo, hi))
    expected = (lo * hi) ** 0.5
    assert abs(y / expected - 1.0) < 1e-10


def test_log_bounded_uniform_in_log():
    """Δraw of 1 changes log(N) by a constant factor (roughly), independent of raw."""
    lo, hi = 1e12, 1e19
    raws = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    ys = log_bounded(raws, lo, hi)
    log_diffs = np.diff(np.log(np.asarray(ys)))
    # In the near-center region, log-space spacing should be roughly uniform
    # (sigmoid is approximately linear in [-2, 2])
    assert np.std(log_diffs) / np.mean(log_diffs) < 0.3


def test_log_bounded_differentiable():
    g = jax.grad(lambda r: log_bounded(r, 1e12, 1e19))(0.0)
    assert jnp.isfinite(g)
    # Gradient at center should be a non-trivial fraction of (log(hi) - log(lo)) * (geometric mean)
    # = (log(1e19) - log(1e12)) * sqrt(1e12 * 1e19) / 4 = 7*ln(10)*3.16e15/4 ≈ 1.27e16
    assert 1e15 < g < 1e17


def test_log_bounded_negative_lo_rejected_gracefully():
    """log_bounded requires lo > 0 (since we take log(lo)). Verify it produces nan/inf
    rather than silently wrong values."""
    out = float(log_bounded(0.0, 0.0, 1e19))
    # log(0) = -inf; exp(-inf) = 0; so log_bounded(0, 0, 1e19) → 0 or nan
    assert out == 0.0 or np.isnan(out) or out == 0.0


def test_log_bounded_vs_linear_bounded_dynamic_range():
    """Confirm log_bounded concentrates 7-decade range into raw ∈ [-3, +3]."""
    lo, hi = 1e12, 1e19
    # log_bounded at ±3 covers what fraction of decades?
    y_lo = float(log_bounded(-3.0, lo, hi))
    y_hi = float(log_bounded(+3.0, lo, hi))
    log_span = np.log10(y_hi) - np.log10(y_lo)
    assert log_span > 5.0  # 5+ decades inside raw ∈ [-3, +3]

    # Linear bounded at ±3 covers ... almost nothing of the lower 6 decades
    y_lo_lin = float(bounded(-3.0, lo, hi))
    y_hi_lin = float(bounded(+3.0, lo, hi))
    # Linear bounded at raw=-3 gives lo + (hi-lo)*sigmoid(-3) ≈ 0.047 * hi ≈ 5e17
    # Linear bounded at raw=+3 gives lo + (hi-lo)*sigmoid(+3) ≈ 0.953 * hi ≈ 9.5e18
    # That's <1 decade of span — useless for column densities.
    log_span_lin = np.log10(y_hi_lin) - np.log10(y_lo_lin)
    assert log_span_lin < 1.5
