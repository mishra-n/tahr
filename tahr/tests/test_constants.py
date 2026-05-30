"""Tests for tahr._constants."""

import jax

import tahr
from tahr._constants import (
    C_AS,
    C_KMS,
    PREFACTOR_TAU_CM2_HZ,
    SQRT_PI,
    THERMAL_B_COEF,
)


def test_thermal_b_coef_numerical_value():
    # The spec stated 0.12849, but sqrt(2 k_B / m_u) with modern CODATA = 0.12895 km/s/sqrt(K).
    # The spec's HI sanity check (12.85 km/s for T=1e4 K, m=1.008) is consistent with 0.12895.
    assert abs(THERMAL_B_COEF - 0.12895) < 1e-4


def test_prefactor_tau_numerical_value():
    assert abs(PREFACTOR_TAU_CM2_HZ - 0.0265400) < 1e-5


def test_c_kms_numerical_value():
    assert abs(C_KMS - 299792.458) < 1e-6


def test_c_as_consistent_with_c_kms():
    # Speed of light in Å/s should be (km/s value) × 10^13 (km → Å: ×10^13)
    assert abs(C_AS / 1e13 - C_KMS) < 1e-4


def test_sqrt_pi():
    import math

    assert abs(SQRT_PI - math.sqrt(math.pi)) < 1e-15


def test_thermal_b_for_hydrogen_at_1e4_kelvin():
    # Sanity: b_thermal(HI, 1e4 K) = THERMAL_B_COEF * sqrt(1e4 / 1.008) ≈ 12.79 km/s
    b = THERMAL_B_COEF * (1e4 / 1.008) ** 0.5
    assert 12.0 < b < 13.0


def test_x64_enabled_after_import():
    assert tahr is not None
    assert jax.config.jax_enable_x64 is True
