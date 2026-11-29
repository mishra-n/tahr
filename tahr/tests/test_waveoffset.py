"""Tests for fitted wavelength-calibration offsets (tahr.waveoffset)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tahr import (
    AbsorptionPipeline,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    build_wave_offset,
    least_squares_fit,
    physical_summary,
)
from tahr._constants import C_KMS
from tahr._params import walk_param_specs
from tahr.mcmc.axis import x_to_y

# Two well-separated transitions of the same ion: one inside the offset range, one
# outside. That is what makes an offset identifiable rather than degenerate with v.
_IN_RANGE = 1025.7223      # HI_1025
_OUT_RANGE = 1215.6701     # HI_1215
_SPLIT = 1100.0


def _absorber(v=0.0, N=3e14, b=15.0):
    return build_voigt_absorber(
        line_tempnames=["HI_1215", "HI_1025"], z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": b},
        N_initial={"HI": N}, v_initial=v,
    )


def _grid(n=4000):
    return np.linspace(1015.0, 1226.0, n)


def _synthetic(dv_true, noise=0.01, seed=0):
    """Spectrum in which only the lambda < _SPLIT line is displaced by dv_true."""
    truth = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT, dv_init=dv_true),),
    )
    wave = _grid()
    flux = np.asarray(truth(jnp.asarray(wave)))
    rng = np.random.default_rng(seed)
    return Spectrum.from_arrays(wave, flux + rng.normal(0, noise, wave.size),
                                noise * np.ones_like(wave))


def _windows():
    return LineWindowSet.uniform(tempnames=["HI_1215", "HI_1025"], z=0.0, vmin=-400.0, vmax=400.0)


def test_offset_shifts_only_inside_its_range():
    off = build_wave_offset("fuse_dv", 900.0, _SPLIT, dv_init=30.0)
    w = jnp.asarray([1000.0, 1050.0, 1150.0, 1200.0])
    shifted = np.asarray(w * off.factor(w))
    assert shifted[0] > 1000.0 and shifted[1] > 1050.0          # inside: shifted
    np.testing.assert_allclose(shifted[2:], [1150.0, 1200.0])   # outside: untouched
    assert float(off.dv_kms()) == pytest.approx(30.0, abs=1e-6)


def test_offset_appears_last_in_flat_order():
    """Spec order must match equinox leaf order, or every parameter is mislabelled."""
    import equinox as eqx
    import jax

    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT),),
    )
    specs = walk_param_specs(pipe)
    assert specs[-1].name == "fuse_dv"
    assert specs[-1].kind == "wave_offset" and specs[-1].logical_kind == "dv"
    assert not specs[-1].uses_log          # a velocity can be negative
    filt = jax.tree_util.tree_map(eqx.is_inexact_array, pipe)
    trainable, _ = eqx.partition(pipe, filt)
    n_leaves = sum(int(np.size(x)) for x in jax.tree_util.tree_leaves(trainable))
    assert n_leaves == len(specs)


@pytest.mark.parametrize("dv_true", [-25.0, 18.0])
def test_lm_recovers_injected_offset(dv_true):
    spectrum = _synthetic(dv_true)
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(v=0.0),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT, dv_init=0.0),),
    )
    res = least_squares_fit(pipe, spectrum, _windows(), max_steps=300)
    got = float(res.pipeline.wave_offsets[0].dv_kms())
    assert got == pytest.approx(dv_true, abs=1.5)
    # the out-of-range line pins the absorber velocity near truth (0)
    assert abs(float(physical_summary(res)["absorber_0_v"]["value"])) < 5.0


def test_offset_is_reported_by_physical_summary():
    spectrum = _synthetic(12.0)
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT),),
    )
    res = least_squares_fit(pipe, spectrum, _windows(), max_steps=200)
    summ = physical_summary(res)
    assert "fuse_dv" in summ
    assert np.isfinite(summ["fuse_dv"]["value"])


def _corr(res, name_a, name_b):
    names = [s.name for s in walk_param_specs(res.pipeline)]
    i, j = names.index(name_a), names.index(name_b)
    cov = res.cov_raw
    denom = np.sqrt(cov[i, i] * cov[j, j])
    return float(cov[i, j] / denom) if denom > 0 else 0.0


def test_offset_covering_all_lines_is_degenerate_with_v():
    """A dv whose range contains every transition is exactly degenerate with v.

    ``cov_raw`` is ``pinv(JtJ + ridge)``, so the ridge gives the singular direction a
    finite (meaningless) sigma rather than infinity — the degeneracy shows up as a
    correlation of ~-1 instead. Contrast with the identified case below.
    """
    spectrum = _synthetic(0.0)
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("all_dv", 900.0, 1300.0),),   # covers BOTH lines
    )
    res = least_squares_fit(pipe, spectrum, _windows(), max_steps=200)
    assert abs(_corr(res, "all_dv", "absorber_0_v")) > 0.9


def test_offset_over_a_subset_of_lines_is_identified():
    """The same offset restricted to one of the two lines is NOT degenerate."""
    spectrum = _synthetic(0.0)
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT),),  # HI_1025 only
    )
    res = least_squares_fit(pipe, spectrum, _windows(), max_steps=200)
    assert abs(_corr(res, "fuse_dv", "absorber_0_v")) < 0.9


def test_offsets_are_live_under_varpro_marginalization():
    """The marginalized/VarPro path is a SEPARATE forward model (model_affine_parts).

    If it ignores wave_offsets the production LM silently fits an inert parameter,
    so assert the marginal model actually responds to dv.
    """
    from tahr import ContinuumPrior, mosaic_from_windows
    from tahr.linear_marginal import model_affine_parts

    spectrum = _synthetic(0.0)
    windows = _windows()
    cont = mosaic_from_windows(spectrum, windows, scale="unity", n_interior_knots=3,
                               init="unity", bc_type="natural")
    wave = jnp.asarray(spectrum.wave_aa)

    def model_for(dv):
        pipe = AbsorptionPipeline(
            absorbers=(_absorber(),), continuum=cont, lsf=IdentityLSF(),
            wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT, dv_init=dv),),
        )
        # Inside a continuum piece c0 == 0, so ALL the absorption lives in the basis
        # columns, not in m0. Reconstruct the full affine model at unit knot values.
        m0, cols = model_affine_parts(pipe, wave)
        return np.asarray(m0) + np.asarray(cols).sum(axis=0)

    assert np.max(np.abs(model_for(25.0) - model_for(0.0))) > 1e-3
    # and the shift must be confined to the offset's own range
    diff = np.abs(model_for(25.0) - model_for(0.0))
    assert diff[np.asarray(spectrum.wave_aa) > _SPLIT].max() < 1e-9
    assert ContinuumPrior is not None       # import guard, keeps the symbol used


def test_build_wave_offset_rejects_bad_names():
    with pytest.raises(ValueError, match="_dv"):
        build_wave_offset("fuse_shift", 900.0, 1100.0)
    with pytest.raises(ValueError, match="absorber_"):
        build_wave_offset("absorber_0_dv", 900.0, 1100.0)
    with pytest.raises(ValueError):
        build_wave_offset("x_dv", 1100.0, 900.0)


def test_fastlike_matches_jax_with_wave_offsets():
    """The NumPy twin must reproduce the JAX log-posterior WITH an offset live.

    This replaces an earlier test that asserted the twin *refused* offsets. The
    refusal was the thing being fixed: it forced any pipeline with a wavecal offset
    onto the single-process JAX backend. What matters now is agreement, and it is
    checked at several dv values -- agreeing only at dv = 0, or only at the point
    the build-time verify happens to probe, would hide a wrong sign or a mask that
    is off by a pixel.
    """
    from tahr.fastlike.model import NumpyLogPosterior
    from tahr.mcmc.backends import freeze_model_spec
    from tahr.mcmc.problem import build_problem

    spectrum = _synthetic(0.0)
    windows = _windows()
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT),),
    )
    problem = build_problem(pipe, spectrum, windows)
    assert "fuse_dv" in problem.param_names
    spec = freeze_model_spec(problem, pipe, spectrum, windows, verify=False)
    assert len(spec.wave_offsets) == 1
    # The mask must select the in-range line's pixels and nothing above the split.
    assert spec.wave_offsets[0].mask.any()
    assert not spec.wave_offsets[0].mask[spec.wave_eval > _SPLIT].any()

    twin = NumpyLogPosterior(spec)
    i_dv = list(problem.param_names).index("fuse_dv")
    x0 = np.asarray(problem.x_init, dtype=np.float64)
    for dv in (-25.0, -8.0, 0.0, 8.0, 25.0):
        x = x0.copy()
        x[i_dv] = dv
        y = np.asarray(x_to_y(jnp.asarray(x), problem.lo_axis, problem.hi_axis))
        got = float(twin(y))
        want = float(problem.log_posterior_from_y(jnp.asarray(y)))
        assert np.isfinite(want)
        assert abs(got - want) < 1e-6, f"dv={dv}: twin {got} vs jax {want}"


def test_fastlike_offset_actually_moves_the_likelihood():
    """Guard against the offset being wired in but inert.

    The twin's y-vector has the right length whether or not the offset does
    anything, so equality alone cannot distinguish 'correct' from 'ignored'. This
    asserts the log-posterior genuinely responds to dv.
    """
    from tahr.fastlike.model import NumpyLogPosterior
    from tahr.mcmc.backends import freeze_model_spec
    from tahr.mcmc.problem import build_problem

    spectrum = _synthetic(20.0)      # data generated WITH a 20 km/s offset
    windows = _windows()
    pipe = AbsorptionPipeline(
        absorbers=(_absorber(),), continuum=None, lsf=IdentityLSF(),
        wave_offsets=(build_wave_offset("fuse_dv", 900.0, _SPLIT),),
    )
    problem = build_problem(pipe, spectrum, windows)
    twin = NumpyLogPosterior(freeze_model_spec(problem, pipe, spectrum, windows, verify=False))
    i_dv = list(problem.param_names).index("fuse_dv")
    x0 = np.asarray(problem.x_init, dtype=np.float64)

    def lp(dv):
        x = x0.copy()
        x[i_dv] = dv
        y = np.asarray(x_to_y(jnp.asarray(x), problem.lo_axis, problem.hi_axis))
        return float(twin(y))

    assert lp(20.0) > lp(-20.0) + 1.0
