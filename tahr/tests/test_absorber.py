"""Tests for tahr.absorber.

Critical correctness check: τ values are validated against an independent hand-rolled
computation using scipy.special.wofz (the reference Faddeeva implementation). If
this test fails, do NOT proceed to downstream modules.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy import units as u
from scipy.special import wofz

from tahr._constants import C_AS, C_KMS, PREFACTOR_TAU_CM2_HZ, SQRT_PI
from tahr.absorber import (
    VoigtAbsorber,
    build_absorber_components,
    build_voigt_absorber,
)
from tahr.atomic import CATALOG
from tahr.bijectors import bounded, log_bounded


def _hand_tau_single_line(
    wavelengths_aa: np.ndarray,
    lam0_aa: float,
    f_osc: float,
    gamma_hz: float,
    N: float,
    b_kms: float,
    z: float,
    v_kms: float,
) -> np.ndarray:
    """Reference τ(λ) using scipy.special.wofz directly. No JAX, no exojax."""
    one_plus_z_eff = (1.0 + z) * (1.0 + v_kms / C_KMS)
    nu_rest = C_AS / (wavelengths_aa / one_plus_z_eff)
    nu0 = C_AS / lam0_aa
    sigma_D = b_kms * nu0 / C_KMS
    a = gamma_hz / (4.0 * np.pi * sigma_D)
    u_grid = (nu_rest - nu0) / sigma_D
    H = np.real(wofz(u_grid + 1j * a))
    return N * PREFACTOR_TAU_CM2_HZ * f_osc / (SQRT_PI * sigma_D) * H


def test_build_voigt_absorber_lya_single_line():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
        v_initial=0.0,
    )
    assert absorber.n_ions == 1
    assert absorber.distinct_ions == ("HI",)
    assert absorber.line_tempnames == ("HI_1215",)


def test_tau_matches_scipy_wofz_lya():
    """The critical correctness check (spec §12 step 6)."""
    z, v = 0.0, 0.0
    T, b_other = 1e4, 10.0
    N_hi = 1e14

    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b_other},
        N_initial={"HI": N_hi},
        v_initial=v,
    )

    line = CATALOG.lookup("HI_1215")
    # Reference b: total Doppler for HI at T=1e4 K, b_other=10 km/s
    from tahr._constants import THERMAL_B_COEF

    b_th = THERMAL_B_COEF * (T / line.mass_amu) ** 0.5
    b_total = np.sqrt(b_th**2 + b_other**2)

    # Eval at +/- 50 km/s around line center
    lam0 = line.lam0_aa
    vels = np.linspace(-50, 50, 21)
    wave = lam0 * (1.0 + vels / C_KMS)

    tau_tahr = np.asarray(absorber.tau(jnp.asarray(wave)))
    tau_ref = _hand_tau_single_line(
        wave, lam0, line.f, line.gamma_hz, N_hi, b_total, z, v
    )
    np.testing.assert_allclose(tau_tahr, tau_ref, rtol=1e-4)


def test_tau_at_line_center_is_finite_and_positive():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.5,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
        v_initial=0.0,
    )
    lam0 = CATALOG.lookup("HI_1215").lam0_aa * (1.0 + 0.5)
    wave = jnp.asarray([lam0])
    tau = absorber.tau(wave)
    assert jnp.isfinite(tau[0])
    assert tau[0] > 0


def test_two_transitions_share_column_density():
    """HI_1215 + HI_1025 share N(HI). At low-tau, EW ratio = (f_A * λ_A²) / (f_B * λ_B²)."""
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0},
        N_initial={"HI": 1e12},  # low N to stay in linear regime
        v_initial=0.0,
    )
    lya = CATALOG.lookup("HI_1215")
    lyb = CATALOG.lookup("HI_1025")

    # Eval over each line center
    wave_a = jnp.linspace(lya.lam0_aa - 1.0, lya.lam0_aa + 1.0, 401)
    wave_b = jnp.linspace(lyb.lam0_aa - 1.0, lyb.lam0_aa + 1.0, 401)
    tau_a = np.asarray(absorber.tau(wave_a))
    tau_b = np.asarray(absorber.tau(wave_b))
    # In the optically thin limit, EW = ∫τ dλ. At N=1e12, τ << 1.
    ew_a = np.trapezoid(tau_a, np.asarray(wave_a))
    ew_b = np.trapezoid(tau_b, np.asarray(wave_b))
    expected_ratio = (lya.f * lya.lam0_aa**2) / (lyb.f * lyb.lam0_aa**2)
    actual_ratio = ew_a / ew_b
    assert abs(actual_ratio / expected_ratio - 1.0) < 0.01


def test_tau_is_differentiable_with_jit():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
        v_initial=0.0,
    )
    wave = jnp.linspace(1210.0, 1221.0, 50)

    @eqx.filter_jit
    def loss(a, w):
        return a.tau(w).sum()

    out = loss(absorber, wave)
    assert jnp.isfinite(out)

    grad = eqx.filter_grad(loss)(absorber, wave)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_inexact_array))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    # At least one gradient is non-zero (the model isn't constant in its params)
    assert any(jnp.any(leaf != 0) for leaf in leaves)


def test_jit_matches_non_jit():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.3,
        broadening_spec={"kind": "thermal", "T_initial": 2e4, "b_other_initial": 12.0},
        N_initial={"HI": 5e13},
        v_initial=-15.0,
    )
    wave = jnp.linspace(1570.0, 1585.0, 100)
    tau_eager = absorber.tau(wave)
    tau_jit = jax.jit(lambda a, w: a.tau(w))(absorber, wave)
    # atol of 1e-30 covers the subnormal-value region where JIT and eager can disagree
    # at the last-bit level. Values that matter (τ > 1e-10) round-trip exactly.
    np.testing.assert_allclose(np.asarray(tau_eager), np.asarray(tau_jit), rtol=1e-10, atol=1e-30)


def test_bounds_roundtrip_for_n():
    """Init N=5e14 with bounds (1e12, 1e19) → log_bounded(raw, lo, hi) recovers 5e14.

    N parameters use log_bounded (sigmoid in log-space) since they span many decades.
    """
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 5e14},
        v_initial=0.0,
        bounds={"N_HI": (1e12, 1e19)},
    )
    recovered = float(log_bounded(absorber.N_raw_per_ion[0], 1e12, 1e19))
    assert abs(recovered / 5e14 - 1.0) < 1e-6


def test_velocity_shift_blueshifts_observed_wavelength():
    """If v is negative (blueshifted), the line peak moves to shorter observed λ."""
    z = 0.5
    lam0 = CATALOG.lookup("HI_1215").lam0_aa
    lam_obs_0 = lam0 * (1.0 + z)

    absorber_neg = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=z,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 5.0},
        N_initial={"HI": 1e15},
        v_initial=-100.0,
    )
    wave = jnp.linspace(lam_obs_0 - 2.0, lam_obs_0 + 2.0, 401)
    tau = np.asarray(absorber_neg.tau(wave))
    peak_idx = int(np.argmax(tau))
    # Peak should sit blueward of lam_obs_0
    assert wave[peak_idx] < lam_obs_0


def test_factory_accepts_quantity_bounds():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14},
        v_initial=0.0,
        bounds={
            "v": (-130 * u.km / u.s, 20 * u.km / u.s),
            "T": (1e3 * u.K, 1e6 * u.K),
        },
    )
    assert absorber.v_lo == -130.0
    assert absorber.v_hi == 20.0
    # Broadening's T bounds
    assert absorber.broadening.T_lo == 1e3
    assert absorber.broadening.T_hi == 1e6


def test_factory_per_ion_total_broadening():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215", "OVI_1031"],
        z=0.0,
        broadening_spec={"kind": "per_ion_total", "b_initial": {"HI": 18.0, "OVI": 25.0}},
        N_initial={"HI": 1e14, "OVI": 1e13},
    )
    assert absorber.n_ions == 2
    # Sanity: b for HI line is ~18, b for OVI line is ~25
    b_per_line = absorber.broadening.b_per_line(
        jnp.asarray(absorber.line_mass_amu), jnp.asarray(absorber.line_ion_idx)
    )
    np.testing.assert_allclose(np.asarray(b_per_line), [18.0, 25.0], rtol=1e-4)


def test_factory_grouped_thermal():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215", "CIV_1548", "OVI_1031"],
        z=0.0,
        broadening_spec={
            "kind": "grouped_thermal",
            "groups": {"low": ["HI"], "high": ["CIV", "OVI"]},
            "T_initial": {"low": 1e4, "high": 1e5},
            "b_other_initial": 5.0,
        },
        N_initial={"HI": 1e14, "CIV": 1e13, "OVI": 1e13},
    )
    # CIV and OVI share T_high; HI alone has T_low
    bw = absorber.broadening
    assert len(bw.T_lo_per_group) == 2
    assert len(bw.ion_to_group_idx) == 3


def test_unknown_tempname_raises():
    with pytest.raises(KeyError, match="NotALine"):
        build_voigt_absorber(
            line_tempnames=["NotALine"],
            z=0.0,
            broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
            N_initial=1e14,
        )


def test_empty_tempnames_raises():
    with pytest.raises(ValueError):
        build_voigt_absorber(
            line_tempnames=[],
            z=0.0,
            broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        )


def test_freeze_kwarg_default_empty():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial=1e14,
    )
    assert absorber.frozen_params == frozenset()


def test_freeze_kwarg_v_records():
    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "frozen", "b_kms": 18.5},
        N_initial=1e14,
        freeze=("v",),
    )
    assert absorber.frozen_params == frozenset({"v"})


def test_freeze_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown freeze"):
        build_voigt_absorber(
            line_tempnames=["HI_1215"],
            z=0.0,
            broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
            N_initial=1e14,
            freeze=("wibble",),
        )


def test_freeze_v_excludes_v_raw_from_default_fit_filter():
    """End-to-end: an absorber built with freeze=('v',) ends up with v_raw frozen
    when least_squares_fit uses its default filter."""
    import equinox as eqx
    import jax

    from tahr.fit import _apply_absorber_freezes
    from tahr import AbsorptionPipeline, IdentityLSF

    absorber_frozen = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "frozen", "b_kms": 18.5},
        N_initial=1e14,
        freeze=("v",),
    )
    absorber_free = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "frozen", "b_kms": 18.5},
        N_initial=1e14,
    )

    pipeline = AbsorptionPipeline(
        absorbers=(absorber_frozen, absorber_free), continuum=None, lsf=IdentityLSF()
    )

    base_filter = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
    effective = _apply_absorber_freezes(base_filter, pipeline)

    # Frozen absorber: v_raw should be False
    assert effective.absorbers[0].v_raw is False
    # Free absorber: v_raw should be True
    assert effective.absorbers[1].v_raw is True
    # N_raw_per_ion should always be True (not frozen)
    assert bool(jax.tree_util.tree_leaves(effective.absorbers[0].N_raw_per_ion)[0]) is True


def test_freeze_T_excludes_T_raw_in_thermal_broadening():
    """freeze=('T',) masks the ThermalBroadening T_raw."""
    import equinox as eqx
    import jax

    from tahr.fit import _apply_absorber_freezes
    from tahr import AbsorptionPipeline, IdentityLSF

    absorber = build_voigt_absorber(
        line_tempnames=["HI_1215"],
        z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial=1e14,
        freeze=("T",),
    )
    pipeline = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())
    base_filter = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
    effective = _apply_absorber_freezes(base_filter, pipeline)
    assert effective.absorbers[0].broadening.T_raw is False
    # b_other_raw still trainable
    assert effective.absorbers[0].broadening.b_other_raw is True


# --- build_absorber_components ---

_THERMAL = {"kind": "thermal", "T_initial": 1e4, "b_other_initial": 15.0}


def test_build_absorber_components_count_and_v_init():
    comps = build_absorber_components(
        ["SiII_1526", "OI_1302"],
        z=0.0173,
        v_initials=(5.0, 15.0, 45.0),
        broadening_spec=_THERMAL,
        N_initial=1e12,
        bounds={"v": (-10.0, 100.0), "b_other": (2.0, 100.0), "T": (1e4, 1e5)},
        N_bounds_default=(1e9, 1e18),
    )
    assert len(comps) == 3
    for c, vi in zip(comps, (5.0, 15.0, 45.0)):
        assert abs(float(bounded(c.v_raw, c.v_lo, c.v_hi)) - vi) < 1e-5
        assert (c.v_lo, c.v_hi) == (-10.0, 100.0)
        assert all(lo == 1e9 for lo in c.N_lo_per_ion)
        assert all(hi == 1e18 for hi in c.N_hi_per_ion)


def test_build_absorber_components_n_override_only_hi():
    c = build_absorber_components(
        ["HI_1215", "SiII_1526"],
        z=0.0,
        v_initials=(0.0,),
        broadening_spec=_THERMAL,
        N_bounds_default=(1e9, 1e18),
        N_bounds_overrides={"HI": (1e9, 1e21)},
    )[0]
    ix = c.distinct_ions.index("HI")
    assert c.N_hi_per_ion[ix] == 1e21
    for j in range(len(c.distinct_ions)):
        if j != ix:
            assert c.N_hi_per_ion[j] == 1e18


def test_build_absorber_components_explicit_bounds_win_over_default():
    c = build_absorber_components(
        ["HI_1215"],
        z=0.0,
        v_initials=(0.0,),
        broadening_spec=_THERMAL,
        N_bounds_default=(1e9, 1e18),
        bounds={"N_HI": (1e12, 1e16)},
    )[0]
    ix = c.distinct_ions.index("HI")
    assert (c.N_lo_per_ion[ix], c.N_hi_per_ion[ix]) == (1e12, 1e16)


def test_build_absorber_components_different_line_sets_in_one_pipeline():
    from tahr import AbsorptionPipeline, IdentityLSF

    low = build_absorber_components(
        ["SiII_1526", "OI_1302"], z=0.0173, v_initials=(0.0,), broadening_spec=_THERMAL
    )
    high = build_absorber_components(
        ["NaI_5891", "NaI_5897"], z=0.0173, v_initials=(0.0, 10.0), broadening_spec=_THERMAL
    )
    pipe = AbsorptionPipeline(absorbers=low + high, continuum=None, lsf=IdentityLSF())
    assert len(pipe.absorbers) == 3
    assert pipe.absorbers[0].line_tempnames == ("SiII_1526", "OI_1302")
    assert pipe.absorbers[2].line_tempnames == ("NaI_5891", "NaI_5897")


def test_build_absorber_components_empty_v_initials_raises():
    with pytest.raises(ValueError):
        build_absorber_components(
            ["HI_1215"], z=0.0, v_initials=(), broadening_spec=_THERMAL
        )
