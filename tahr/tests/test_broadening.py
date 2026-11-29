"""Tests for TurbFractionBroadening — the (b_ref, f_turb) reparametrization.

Locks three invariants:
1. Physics identity with ThermalBroadening: converted inits give the SAME
   b_per_line for every ion mass (the reparametrization changes geometry, not
   the model).
2. Derived-quantity round trip via turbfrac_to_T / turbfrac_to_b_turb.
3. Flat-order/registry alignment (same contract test_params.py locks for the
   other broadening kinds).
"""

from __future__ import annotations

import pytest

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    TurbFractionBroadening,
    build_voigt_absorber,
    turbfrac_to_b_turb,
    turbfrac_to_T,
)
from tahr._constants import THERMAL_B_COEF
from tahr._params import walk_param_specs
from tahr.bijectors import bounded
from tahr.fit import _apply_absorber_freezes, _flatten_trainable

T0, B_OTHER0 = 1.8e4, 9.0
LINES = ["HI_1215", "CIV_1548", "OVI_1031"]          # masses ~1, 12, 16 amu
N_INIT = {"HI": 1e14, "CIV": 1e13, "OVI": 1e13}


def _thermal_abs(**kw):
    return build_voigt_absorber(
        line_tempnames=LINES, z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": T0, "b_other_initial": B_OTHER0},
        N_initial=N_INIT, bounds={"T": (1e3, 1e6), "b_other": (0.5, 100.0)}, **kw)


def _turbfrac_abs(**kw):
    # thermal-mode init form: exact conversion from (T, b_other)
    return build_voigt_absorber(
        line_tempnames=LINES, z=0.0,
        broadening_spec={"kind": "turb_frac", "T_initial": T0, "b_other_initial": B_OTHER0},
        N_initial=N_INIT, bounds={"b_ref": (0.5, 100.0)}, **kw)


def _pipe(*absorbers):
    return AbsorptionPipeline(absorbers=tuple(absorbers), continuum=None, lsf=IdentityLSF())


def _trainable_flat_size(pipeline) -> int:
    filter_fn = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
    filter_fn = _apply_absorber_freezes(filter_fn, pipeline)
    trainable, _ = eqx.partition(pipeline, filter_fn)
    return int(_flatten_trainable(trainable).size)


def test_turbfrac_matches_thermal_b_per_line():
    a_th = _thermal_abs()
    a_tf = _turbfrac_abs()
    mass = jnp.asarray(a_th.line_mass_amu)
    idx = jnp.asarray(a_th.line_ion_idx)
    b_th = np.asarray(a_th.broadening.b_per_line(mass, idx))
    b_tf = np.asarray(a_tf.broadening.b_per_line(mass, idx))
    np.testing.assert_allclose(b_tf, b_th, rtol=1e-12)


def test_turbfrac_hand_formula_and_defaults():
    a = _turbfrac_abs()
    br = a.broadening
    assert isinstance(br, TurbFractionBroadening)
    # default reference mass = lightest ion present (HI)
    assert br.ref_mass_amu == min(a.line_mass_amu)
    b_ref = float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi))
    f = float(bounded(br.f_turb_raw, 0.0, 1.0))
    mass = np.asarray(a.line_mass_amu)
    expect = b_ref * np.sqrt(f + (1.0 - f) * br.ref_mass_amu / mass)
    got = np.asarray(br.b_per_line(jnp.asarray(mass), jnp.asarray(a.line_ion_idx)))
    np.testing.assert_allclose(got, expect, rtol=1e-12)
    # at m == ref mass, b_line == b_ref exactly
    ref_row = np.argmin(mass)
    np.testing.assert_allclose(got[ref_row], b_ref, rtol=1e-12)


def test_turbfrac_derived_roundtrip():
    br = _turbfrac_abs().broadening
    b_ref = float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi))
    f = float(bounded(br.f_turb_raw, 0.0, 1.0))
    np.testing.assert_allclose(turbfrac_to_T(b_ref, f, br.ref_mass_amu), T0, rtol=1e-9)
    np.testing.assert_allclose(turbfrac_to_b_turb(b_ref, f), B_OTHER0, rtol=1e-9)
    # helpers are array-friendly (posterior post-processing path)
    arrT = turbfrac_to_T(np.full(4, b_ref), np.full(4, f), br.ref_mass_amu)
    np.testing.assert_allclose(arrT, np.full(4, T0), rtol=1e-9)
    # consistency with THERMAL_B_COEF: thermal width at ref mass closes the identity
    b_th_ref = THERMAL_B_COEF * np.sqrt(T0 / br.ref_mass_amu)
    np.testing.assert_allclose(b_ref**2, B_OTHER0**2 + b_th_ref**2, rtol=1e-9)


def test_turbfrac_spec_order_and_size():
    p = _pipe(_turbfrac_abs())
    specs = walk_param_specs(p)
    names = [s.name for s in specs]
    assert names == [
        "absorber_0_N_HI", "absorber_0_N_CIV", "absorber_0_N_OVI",
        "absorber_0_v", "absorber_0_b_ref", "absorber_0_f_turb",
    ]
    assert len(names) == _trainable_flat_size(p)
    by = {s.name: s for s in specs}
    assert by["absorber_0_b_ref"].uses_log is False
    assert by["absorber_0_f_turb"].uses_log is False
    assert (by["absorber_0_f_turb"].lo, by["absorber_0_f_turb"].hi) == (0.0, 1.0)
    assert by["absorber_0_f_turb"].logical_kind == "fturb"


def test_turbfrac_freeze_b_freezes_both():
    p = _pipe(_turbfrac_abs(freeze=("b",)))
    names = [s.name for s in walk_param_specs(p)]
    assert names == ["absorber_0_N_HI", "absorber_0_N_CIV", "absorber_0_N_OVI",
                     "absorber_0_v"]
    assert len(names) == _trainable_flat_size(p)


def test_turbfrac_explicit_init_form():
    a = build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 22.0,
                         "f_turb_initial": 0.4, "ref_mass_amu": 1.008},
        N_initial={"HI": 1e14}, bounds={"b_ref": (1.0, 80.0)})
    br = a.broadening
    assert br.ref_mass_amu == 1.008
    np.testing.assert_allclose(float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi)),
                               22.0, rtol=1e-9)
    np.testing.assert_allclose(float(bounded(br.f_turb_raw, 0.0, 1.0)), 0.4, rtol=1e-9)


# --- thermal -> turb_frac converter (LM descends in Cartesian, MCMC samples in polar) ---

def _thermal_pipe(specs, bounds=None):
    """(T, b_other, v) triples -> a 3-ion pipeline using ThermalBroadening."""
    from tahr import AbsorptionPipeline, IdentityLSF, build_voigt_absorber
    bounds = bounds or {"T": (1e3, 1e6), "b_other": (0.0, 30.0), "v": (-100.0, 100.0)}
    lines = ["HI_1215", "OI_1355", "FeII_1144", "NaI_5891"]
    n_init = {"HI": 1e18, "OI": 1e14, "FeII": 1e14, "NaI": 1e11}
    absorbers = tuple(
        build_voigt_absorber(
            line_tempnames=lines, z=0.0,
            broadening_spec={"kind": "thermal", "T_initial": T, "b_other_initial": b},
            N_initial=n_init, v_initial=v, bounds=bounds)
        for T, b, v in specs)
    return AbsorptionPipeline(absorbers=absorbers, continuum=None, lsf=IdentityLSF())


def test_pipeline_to_turbfrac_preserves_the_model_exactly():
    """The whole point: it is a change of COORDINATES, not of model."""
    import numpy as np
    import jax.numpy as jnp
    from tahr.broadening import TurbFractionBroadening, pipeline_to_turbfrac

    pipe = _thermal_pipe([(2.6e4, 15.2, 7.9), (1.9e4, 25.0, 34.1), (1.1e4, 7.1, 44.0)])
    conv = pipeline_to_turbfrac(pipe, T_bounds=(1e3, 1e6), b_NT_bounds=(0.0, 30.0))

    for a, b in zip(pipe.absorbers, conv.absorbers):
        assert isinstance(b.broadening, TurbFractionBroadening)
        for mass in (1.008, 15.999, 22.990, 55.845):
            ma, idx = jnp.asarray([mass]), jnp.asarray([0])
            got = float(b.broadening.b_per_line(ma, idx)[0])
            want = float(a.broadening.b_per_line(ma, idx)[0])
            assert got == pytest.approx(want, rel=1e-14)

    wave = jnp.asarray(np.linspace(1210.0, 1620.0, 3000))
    assert np.max(np.abs(np.asarray(pipe(wave)) - np.asarray(conv(wave)))) < 1e-12


def test_pipeline_to_turbfrac_recovers_T_and_b_NT():
    from tahr.bijectors import bounded
    from tahr.broadening import (pipeline_to_turbfrac, turbfrac_to_b_turb,
                                 turbfrac_to_T)
    specs = [(2.6e4, 15.2, 7.9), (5.0e4, 3.0, 20.0)]
    conv = pipeline_to_turbfrac(_thermal_pipe(specs),
                                T_bounds=(1e3, 1e6), b_NT_bounds=(0.0, 30.0))
    for (T, b_nt, _), a in zip(specs, conv.absorbers):
        br = a.broadening
        b_ref = float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi))
        f = float(bounded(br.f_turb_raw, br.f_turb_lo, br.f_turb_hi))
        assert float(turbfrac_to_T(b_ref, f, br.ref_mass_amu)) == pytest.approx(T, rel=1e-9)
        assert float(turbfrac_to_b_turb(b_ref, f)) == pytest.approx(b_nt, rel=1e-9)


def test_pipeline_to_turbfrac_flat_order_is_unchanged():
    """Both classes contribute two array leaves in the same slot, so the sampled
    vector keeps its length and index positions -- only names/uses_log differ."""
    from tahr._params import walk_param_specs
    from tahr.broadening import pipeline_to_turbfrac
    pipe = _thermal_pipe([(2.6e4, 15.2, 7.9), (1.9e4, 25.0, 34.1)])
    conv = pipeline_to_turbfrac(pipe, T_bounds=(1e3, 1e6), b_NT_bounds=(0.0, 30.0))
    before, after = walk_param_specs(pipe), walk_param_specs(conv)
    assert len(before) == len(after)
    assert [s.name for s in before if not s.name.endswith(("_T", "_b_other"))] == \
           [s.name for s in after if not s.name.endswith(("_b_ref", "_f_turb"))]
    assert [s.name for s in after if s.name.endswith(("_b_ref", "_f_turb"))] == \
           ["absorber_0_b_ref", "absorber_0_f_turb",
            "absorber_1_b_ref", "absorber_1_f_turb"]


def test_pipeline_to_turbfrac_refuses_a_frozen_broadening():
    """freeze keys are not equivalent across parametrizations ('T' is a no-op under
    turb_frac; 'b' kills both of its parameters), so refuse rather than reinterpret."""
    from tahr import AbsorptionPipeline, IdentityLSF, build_voigt_absorber
    from tahr.broadening import pipeline_to_turbfrac
    a = build_voigt_absorber(
        line_tempnames=["HI_1215", "OI_1355"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e18, "OI": 1e14}, v_initial=0.0,
        bounds={"T": (1e3, 1e6), "b_other": (0.0, 30.0)}, freeze=("T",))
    pipe = AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=IdentityLSF())
    with pytest.raises(ValueError, match="freeze"):
        pipeline_to_turbfrac(pipe, T_bounds=(1e3, 1e6), b_NT_bounds=(0.0, 30.0))


def test_pipeline_to_turbfrac_passes_through_turbfrac_absorbers():
    from tahr import AbsorptionPipeline, IdentityLSF, build_voigt_absorber
    from tahr.broadening import pipeline_to_turbfrac
    a = build_voigt_absorber(
        line_tempnames=["HI_1215", "OI_1355"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 15.0, "f_turb_initial": 0.3},
        N_initial={"HI": 1e18, "OI": 1e14}, v_initial=0.0)
    pipe = AbsorptionPipeline(absorbers=(a,), continuum=None, lsf=IdentityLSF())
    out = pipeline_to_turbfrac(pipe, T_bounds=(1e3, 1e6), b_NT_bounds=(0.0, 30.0))
    # eqx.tree_at rebuilds the container, so compare values rather than identity
    before, after = pipe.absorbers[0].broadening, out.absorbers[0].broadening
    assert type(after) is type(before)
    assert float(after.b_ref_raw) == float(before.b_ref_raw)
    assert float(after.f_turb_raw) == float(before.f_turb_raw)
    assert (after.b_ref_lo, after.b_ref_hi) == (before.b_ref_lo, before.b_ref_hi)
