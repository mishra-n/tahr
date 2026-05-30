"""Tests for tahr.broadening."""

import jax
import jax.numpy as jnp
import numpy as np

from tahr._constants import THERMAL_B_COEF
from tahr.bijectors import bounded_inv, log_bounded_inv
from tahr.broadening import (
    FrozenBroadening,
    GroupedThermalBroadening,
    PerIonTotalBroadening,
    ThermalBroadening,
)


def _thermal_with(T: float, b_other: float, T_lo=10.0, T_hi=1e8, b_lo=0.1, b_hi=500.0):
    # T uses log_bounded (spans many decades); b_other uses linear bounded.
    return ThermalBroadening(
        T_raw=log_bounded_inv(T, T_lo, T_hi),
        T_lo=T_lo,
        T_hi=T_hi,
        b_other_raw=bounded_inv(b_other, b_lo, b_hi),
        b_other_lo=b_lo,
        b_other_hi=b_hi,
    )


def test_thermal_broadening_hydrogen_at_1e4_kelvin():
    b = _thermal_with(T=1e4, b_other=10.0)
    out = b.b_per_line(jnp.array([1.008]), jnp.array([0]))
    # b_thermal ≈ 12.85 km/s for HI; total = sqrt(12.85^2 + 10^2) ≈ 16.3 km/s
    expected = float(np.sqrt(THERMAL_B_COEF**2 * 1e4 / 1.008 + 100.0))
    assert abs(float(out[0]) - expected) < 1e-5


def test_thermal_broadening_zero_b_other():
    b = _thermal_with(T=1e4, b_other=1e-3)
    out = b.b_per_line(jnp.array([16.0]), jnp.array([0]))  # mass~oxygen
    # Should be dominated by thermal, ≈ THERMAL_B_COEF * sqrt(1e4 / 16)
    expected = THERMAL_B_COEF * (1e4 / 16.0) ** 0.5
    # b_other is tiny but not zero; tolerance is permissive
    assert abs(float(out[0]) - expected) < 0.1


def test_thermal_broadening_differentiable():
    b = _thermal_with(T=1e4, b_other=10.0)
    g_T, g_b = jax.grad(
        lambda T_raw, b_raw: ThermalBroadening(
            T_raw=T_raw,
            T_lo=10.0,
            T_hi=1e8,
            b_other_raw=b_raw,
            b_other_lo=0.1,
            b_other_hi=500.0,
        )
        .b_per_line(jnp.array([1.0]), jnp.array([0]))
        .sum(),
        argnums=(0, 1),
    )(b.T_raw, b.b_other_raw)
    assert jnp.isfinite(g_T)
    assert jnp.isfinite(g_b)
    # Heating raises b → grad w.r.t. T_raw is positive (sigmoid is monotone)
    assert g_T > 0
    assert g_b > 0


def test_grouped_thermal_two_groups():
    # Two ion groups, three ions. Ions 0 and 1 in group 0 (hot), ion 2 in group 1 (cold).
    T_lo = (10.0, 10.0)
    T_hi = (1e8, 1e8)
    T_values = np.array([1e5, 1e4])
    b_other = 5.0
    ion_to_group = (0, 0, 1)
    bw = GroupedThermalBroadening(
        T_raw_per_group=log_bounded_inv(T_values, np.asarray(T_lo), np.asarray(T_hi)),
        T_lo_per_group=T_lo,
        T_hi_per_group=T_hi,
        b_other_raw=bounded_inv(b_other, 0.1, 500.0),
        b_other_lo=0.1,
        b_other_hi=500.0,
        ion_to_group_idx=ion_to_group,
    )
    # Three lines mapping to three different ions with mass=16
    line_mass = jnp.array([16.0, 16.0, 16.0])
    line_ion_idx = jnp.array([0, 1, 2])
    out = bw.b_per_line(line_mass, line_ion_idx)
    # Lines 0 and 1 share T (1e5), line 2 has T=1e4 → lower b
    assert float(out[0]) == float(out[1])
    assert float(out[2]) < float(out[0])


def test_per_ion_total_broadening_ignores_mass():
    """The per-ion-total mode uses b directly: lines of the same ion share b regardless of mass."""
    b_lo = (0.1, 0.1)
    b_hi = (500.0, 500.0)
    b_values = np.array([15.0, 25.0])
    bw = PerIonTotalBroadening(
        b_raw_per_ion=bounded_inv(b_values, np.asarray(b_lo), np.asarray(b_hi)),
        b_lo_per_ion=b_lo,
        b_hi_per_ion=b_hi,
    )
    # Even with mass that should give different thermal contributions, b is fixed per ion.
    out = bw.b_per_line(jnp.array([1.0, 100.0, 1.0]), jnp.array([0, 0, 1]))
    assert abs(float(out[0]) - 15.0) < 1e-5
    assert abs(float(out[1]) - 15.0) < 1e-5
    assert abs(float(out[2]) - 25.0) < 1e-5


def test_frozen_broadening_returns_constant():
    bw = FrozenBroadening(b_kms=18.5)
    out = bw.b_per_line(jnp.array([1.0, 16.0, 56.0]), jnp.array([0, 1, 2]))
    np.testing.assert_allclose(np.asarray(out), 18.5)


def test_frozen_broadening_has_no_trainable_leaves():
    import equinox as eqx

    bw = FrozenBroadening(b_kms=18.5)
    trainable, _ = eqx.partition(bw, eqx.is_inexact_array)
    leaves = jax.tree_util.tree_leaves(trainable)
    # b_kms is static — no JAX array leaves to fit
    assert all(leaf is None or not hasattr(leaf, "shape") for leaf in leaves)


def test_thermal_broadening_static_fields_have_no_grad():
    """T_lo, T_hi, b_other_lo, b_other_hi shouldn't appear in trainable leaves."""
    import equinox as eqx

    bw = _thermal_with(T=1e4, b_other=10.0)
    trainable, _ = eqx.partition(bw, eqx.is_inexact_array)
    leaves = jax.tree_util.tree_leaves(trainable)
    # Two trainable leaves expected: T_raw, b_other_raw
    array_leaves = [leaf for leaf in leaves if hasattr(leaf, "shape")]
    assert len(array_leaves) == 2
