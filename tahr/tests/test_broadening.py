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
LINES = ["LyA", "CIV_1", "OVI_1"]          # masses ~1, 12, 16 amu
N_INIT = {"HI": 1e14, "CIV": 1e13, "OVI": 1e13}


def _thermal_abs(**kw):
    return build_voigt_absorber(
        line_tempnames=LINES, z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": T0, "b_other_initial": B_OTHER0},
        N_initial=N_INIT, bounds={"T": (1e3, 1e6), "b_other": (0.5, 100.0)}, **kw)


def _turbfrac_abs(**kw):
    # legacy-init form: exact conversion from (T, b_other)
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
        line_tempnames=["LyA"], z=0.0,
        broadening_spec={"kind": "turb_frac", "b_ref_initial": 22.0,
                         "f_turb_initial": 0.4, "ref_mass_amu": 1.008},
        N_initial={"HI": 1e14}, bounds={"b_ref": (1.0, 80.0)})
    br = a.broadening
    assert br.ref_mass_amu == 1.008
    np.testing.assert_allclose(float(bounded(br.b_ref_raw, br.b_ref_lo, br.b_ref_hi)),
                               22.0, rtol=1e-9)
    np.testing.assert_allclose(float(bounded(br.f_turb_raw, 0.0, 1.0)), 0.4, rtol=1e-9)
