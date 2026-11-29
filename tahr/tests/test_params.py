"""Invariant tests for :func:`tahr._params.walk_param_specs`.

The flat order of ``walk_param_specs`` MUST match the order and size of the
trainable parameter vector that the LM fit flattens
(:func:`tahr.fit._flatten_trainable`), because the covariance matrix and the MCMC
sample vector are indexed by it. These tests lock that alignment across broadening
kinds, continuum, and freezing — the one place the refactor could silently desync.
"""

from __future__ import annotations

import equinox as eqx
import jax
import numpy as np

from tahr import (
    AbsorptionPipeline,
    ContinuumMosaic,
    IdentityLSF,
    Spectrum,
    build_voigt_absorber,
    piece_from_spectrum,
)
from tahr._params import walk_param_specs
from tahr.fit import _apply_absorber_freezes, _flatten_trainable


def _trainable_flat_size(pipeline) -> int:
    """Size of the LM trainable flat vector, built exactly as least_squares_fit does."""
    filter_fn = jax.tree_util.tree_map(eqx.is_inexact_array, pipeline)
    filter_fn = _apply_absorber_freezes(filter_fn, pipeline)
    trainable, _ = eqx.partition(pipeline, filter_fn)
    return int(_flatten_trainable(trainable).size)


def _thermal(**kw):
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 10.0},
        N_initial={"HI": 1e14}, **kw)


def _grouped():
    return build_voigt_absorber(
        line_tempnames=["HI_1215", "CIV_1548", "OVI_1031"], z=0.0,
        broadening_spec={"kind": "grouped_thermal",
                         "groups": {"low": ["HI"], "high": ["CIV", "OVI"]},
                         "T_initial": {"low": 1e4, "high": 1e5}, "b_other_initial": 5.0},
        N_initial={"HI": 1e14, "CIV": 1e13, "OVI": 1e13})


def _per_ion():
    return build_voigt_absorber(
        line_tempnames=["HI_1215", "OVI_1031"], z=0.0,
        broadening_spec={"kind": "per_ion_total", "b_initial": {"HI": 18.0, "OVI": 25.0}},
        N_initial={"HI": 1e14, "OVI": 1e13})


def _frozen_broad():
    return build_voigt_absorber(
        line_tempnames=["HI_1215"], z=0.0,
        broadening_spec={"kind": "frozen", "b_kms": 30.0}, N_initial={"HI": 1e14})


def _pipe(*absorbers, continuum=None):
    return AbsorptionPipeline(absorbers=tuple(absorbers), continuum=continuum, lsf=IdentityLSF())


def test_thermal_spec_order_and_size():
    p = _pipe(_thermal())
    specs = walk_param_specs(p)
    assert [s.name for s in specs] == [
        "absorber_0_N_HI", "absorber_0_v", "absorber_0_T", "absorber_0_b_other"
    ]
    assert len(specs) == _trainable_flat_size(p)


def test_grouped_thermal_spec_order_and_size():
    p = _pipe(_grouped())
    names = [s.name for s in walk_param_specs(p)]
    assert names == [
        "absorber_0_N_HI", "absorber_0_N_CIV", "absorber_0_N_OVI", "absorber_0_v",
        "absorber_0_T_group0", "absorber_0_T_group1", "absorber_0_b_other"
    ]
    assert len(names) == _trainable_flat_size(p)


def test_per_ion_total_spec_order_and_size():
    p = _pipe(_per_ion())
    names = [s.name for s in walk_param_specs(p)]
    assert names == [
        "absorber_0_N_HI", "absorber_0_N_OVI", "absorber_0_v",
        "absorber_0_b_HI", "absorber_0_b_OVI"
    ]
    assert len(names) == _trainable_flat_size(p)


def test_frozen_broadening_emits_no_broadening_specs():
    p = _pipe(_frozen_broad())
    names = [s.name for s in walk_param_specs(p)]
    assert names == ["absorber_0_N_HI", "absorber_0_v"]
    assert len(names) == _trainable_flat_size(p)


def test_freezing_drops_specs_and_preserves_alignment():
    p = _pipe(_thermal(freeze=("v", "T")))
    names = [s.name for s in walk_param_specs(p)]
    assert names == ["absorber_0_N_HI", "absorber_0_b_other"]
    assert len(names) == _trainable_flat_size(p)


def test_uses_log_flag_matches_param_kind():
    specs = {s.name: s for s in walk_param_specs(_pipe(_grouped()))}
    # N and T use the log_bounded axis; v and b_other are linear.
    assert specs["absorber_0_N_HI"].uses_log is True
    assert specs["absorber_0_T_group0"].uses_log is True
    assert specs["absorber_0_v"].uses_log is False
    assert specs["absorber_0_b_other"].uses_log is False


def test_multi_absorber_then_continuum_order():
    wave = np.linspace(1210, 1220, 400)
    spec = Spectrum.from_arrays(wave, np.ones_like(wave), np.full_like(wave, 0.02))
    piece = piece_from_spectrum(spec, rest_wavelength_aa=1215.67, z=0.0,
                                velocity_domain_kms=(-300., 300.), n_interior_knots=2)
    p = _pipe(_thermal(), _per_ion(), continuum=ContinuumMosaic(pieces=(piece,)))
    names = [s.name for s in walk_param_specs(p)]

    assert names[:4] == [
        "absorber_0_N_HI", "absorber_0_v", "absorber_0_T", "absorber_0_b_other"
    ]
    assert names[4:9] == [
        "absorber_1_N_HI", "absorber_1_N_OVI", "absorber_1_v",
        "absorber_1_b_HI", "absorber_1_b_OVI"
    ]
    cont_names = [n for n in names if n.startswith("continuum_0_")]
    assert names[9:] == cont_names and cont_names  # continuum comes last, non-empty
    # within a piece, all knot-location entries precede the coefficient entries
    first_coef = next(i for i, n in enumerate(cont_names) if "coef" in n)
    assert all("_loc" in n for n in cont_names[:first_coef])
    assert all("coef" in n for n in cont_names[first_coef:])

    assert len(names) == _trainable_flat_size(p)
