"""Soft column-coupling constraints on the least-squares fit."""

import jax.numpy as jnp
import numpy as np
import pytest

from tahr import (
    AbsorptionPipeline,
    ColumnCoupling,
    IdentityLSF,
    LineWindowSet,
    Spectrum,
    build_voigt_absorber,
    least_squares_fit,
    physical_summary,
)
from tahr.constraints import constraint_rows

_IONS = ["HI_1215", "NaI_5891"]


def _abs(N_HI, N_NaI, v):
    return build_voigt_absorber(
        line_tempnames=_IONS, z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 8.0},
        N_initial={"HI": N_HI, "NaI": N_NaI}, v_initial=v,
        bounds={"N_HI": (1e12, 1e20), "N_NaI": (1e9, 1e14), "v": (-100.0, 100.0)})


def _pipe(pairs):
    return AbsorptionPipeline(
        absorbers=tuple(_abs(h, n, v) for h, n, v in pairs),
        continuum=None, lsf=IdentityLSF())


def _cost(pipeline, coupling):
    return float(jnp.sum(coupling.residual_rows(pipeline) ** 2))


# --- the penalty itself ------------------------------------------------------

def test_penalty_is_zero_when_rankings_agree():
    c = ColumnCoupling("NaI", "HI")
    # component 0 has more of BOTH
    assert _cost(_pipe([(1e19, 1e12, 0.0), (1e17, 1e10, 40.0)]), c) == 0.0
    # and the reverse labelling is equally fine: it is a ranking, not an order
    assert _cost(_pipe([(1e17, 1e10, 0.0), (1e19, 1e12, 40.0)]), c) == 0.0


def test_penalty_is_positive_when_rankings_disagree():
    c = ColumnCoupling("NaI", "HI")
    # more Na I but LESS H I — physically backwards
    assert _cost(_pipe([(1e17, 1e12, 0.0), (1e19, 1e10, 40.0)]), c) > 0.0


def test_direction_opposite_inverts_the_sense():
    same = ColumnCoupling("NaI", "HI", direction="same")
    opp = ColumnCoupling("NaI", "HI", direction="opposite")
    agree = _pipe([(1e19, 1e12, 0.0), (1e17, 1e10, 40.0)])
    assert _cost(agree, same) == 0.0
    assert _cost(agree, opp) > 0.0


def test_penalty_is_symmetric_in_the_two_ions():
    p = _pipe([(1e17, 1e12, 0.0), (1e19, 1e10, 40.0)])
    assert _cost(p, ColumnCoupling("NaI", "HI")) == pytest.approx(
        _cost(p, ColumnCoupling("HI", "NaI")))


def test_penalty_scales_with_strength():
    p = _pipe([(1e17, 1e12, 0.0), (1e19, 1e10, 40.0)])
    a = _cost(p, ColumnCoupling("NaI", "HI", strength=1.0))
    b = _cost(p, ColumnCoupling("NaI", "HI", strength=3.0))
    assert b == pytest.approx(9.0 * a, rel=1e-6)


def test_gradient_is_finite_at_the_kink():
    """relu(x)^2 is C1 at 0; a sqrt hinge would be infinite here and upset LM.

    Differentiated through the RAW (pre-bijector) leaf, which is what LM actually
    steps in — and the only thing that can be traced.
    """
    import equinox as eqx
    import jax

    c = ColumnCoupling("NaI", "HI")
    # equal Na I in both components => d_a = 0 => sitting exactly on the kink
    pipe = _pipe([(1e18, 1e11, 0.0), (1e17, 1e11, 40.0)])
    j = list(pipe.absorbers[0].distinct_ions).index("NaI")
    base = np.asarray(pipe.absorbers[0].N_raw_per_ion)

    def cost(raw_j):
        raw = jnp.asarray(base).at[j].set(raw_j)
        pp = eqx.tree_at(lambda q: q.absorbers[0].N_raw_per_ion, pipe, raw)
        return jnp.sum(c.residual_rows(pp) ** 2)

    for delta in (-1e-3, 0.0, 1e-3):        # straddle the equal-ranking kink
        g = float(jax.grad(cost)(jnp.asarray(base[j] + delta)))
        assert np.isfinite(g)
    assert float(jax.grad(cost)(jnp.asarray(base[j]))) == pytest.approx(0.0, abs=1e-9)


def test_absent_ion_and_bad_arguments_raise():
    p = _pipe([(1e18, 1e11, 0.0), (1e18, 1e11, 40.0)])
    with pytest.raises(ValueError, match="not in this absorber"):
        ColumnCoupling("NaI", "OVI").residual_rows(p)
    with pytest.raises(ValueError, match="out of range"):
        ColumnCoupling("NaI", "HI", components=(0, 5)).residual_rows(p)
    with pytest.raises(ValueError, match="direction"):
        ColumnCoupling("NaI", "HI", direction="sideways")
    with pytest.raises(ValueError, match="strength"):
        ColumnCoupling("NaI", "HI", strength=0.0)


def test_single_component_has_nothing_to_couple():
    assert constraint_rows([ColumnCoupling("NaI", "HI")],
                           _pipe([(1e18, 1e11, 0.0)])).size == 0


# --- integration with the fit -----------------------------------------------

def _synth(pairs, seed=0, noise=0.004):
    truth = _pipe(pairs)
    wave = np.linspace(1213.0, 1218.5, 900)
    wave = np.concatenate([wave, np.linspace(5888.0, 5900.0, 900)])
    flux = np.asarray(truth(jnp.asarray(wave)))
    rng = np.random.default_rng(seed)
    spec = Spectrum.from_arrays(wave, flux + rng.normal(0, noise, wave.size),
                                noise * np.ones_like(wave))
    win = LineWindowSet.uniform(tempnames=_IONS, z=0.0, vmin=-150.0, vmax=200.0)
    return spec, win


def test_constraints_empty_is_bit_identical_to_today():
    spec, win = _synth([(3e18, 8e11, 5.0), (2e17, 4e10, 45.0)])
    start = _pipe([(1e18, 1e11, 0.0), (1e18, 1e11, 40.0)])
    a = least_squares_fit(start, spec, win, max_steps=60)
    b = least_squares_fit(start, spec, win, max_steps=60, constraints=())
    assert float(a.final_loss) == float(b.final_loss)


def test_satisfied_constraint_costs_nothing_at_the_optimum():
    """The rows are identically zero at a compliant optimum, so the fit and its
    covariance must be unchanged — the constraint adds no curvature there."""
    spec, win = _synth([(3e18, 8e11, 5.0), (2e17, 4e10, 45.0)])
    start = _pipe([(2e18, 5e11, 2.0), (5e17, 8e10, 42.0)])
    free = least_squares_fit(start, spec, win, max_steps=80)
    tied = least_squares_fit(start, spec, win, max_steps=80,
                             constraints=[ColumnCoupling("NaI", "HI")])
    assert float(constraint_rows([ColumnCoupling("NaI", "HI")],
                                 free.pipeline).sum()) == 0.0
    assert float(tied.final_loss) == pytest.approx(float(free.final_loss), rel=1e-6)


def test_constraint_flips_a_backwards_ranking():
    """With Na I strong in the component that the free fit gives less H I to,
    the coupling must reverse the split."""
    spec, win = _synth([(3e18, 8e11, 5.0), (2e17, 4e10, 45.0)])
    # start deliberately backwards: component 0 gets the small H I
    start = _pipe([(2e17, 8e11, 2.0), (3e18, 4e10, 42.0)])
    tied = least_squares_fit(start, spec, win, max_steps=120,
                             constraints=[ColumnCoupling("NaI", "HI", strength=10.0)])
    rows = constraint_rows([ColumnCoupling("NaI", "HI")], tied.pipeline)
    assert float(jnp.max(rows)) < 1e-6, "constrained fit still ranks the ions oppositely"


# --- margin ------------------------------------------------------------------

def test_margin_zero_reproduces_the_plain_hinge():
    p = _pipe([(1e17, 1e12, 0.0), (1e19, 1e10, 40.0)])
    assert _cost(p, ColumnCoupling("NaI", "HI", margin=0.0)) == pytest.approx(
        _cost(p, ColumnCoupling("NaI", "HI")))


def test_margin_penalises_an_exact_tie():
    """The reason margin exists: a squared hinge has zero gradient at its own
    boundary, so margin=0 converges to 'exactly tied' and never strictly past."""
    tied = _pipe([(1e18, 1e12, 0.0), (1e18, 1e10, 40.0)])     # equal H I
    assert _cost(tied, ColumnCoupling("NaI", "HI", margin=0.0)) == 0.0
    assert _cost(tied, ColumnCoupling("NaI", "HI", margin=0.1)) > 0.0


def test_margin_is_satisfied_once_the_separation_is_met():
    c = ColumnCoupling("NaI", "HI", margin=0.1)               # 0.1 dex required
    # component 0: 10x more Na I and 0.2 dex more H I -> comfortably satisfied
    assert _cost(_pipe([(10 ** 18.2, 1e12, 0.0), (1e18, 1e11, 40.0)]), c) == 0.0
    # only 0.05 dex of H I separation -> short of the margin
    assert _cost(_pipe([(10 ** 18.05, 1e12, 0.0), (1e18, 1e11, 40.0)]), c) > 0.0


def test_margin_must_be_non_negative():
    with pytest.raises(ValueError, match="margin"):
        ColumnCoupling("NaI", "HI", margin=-0.1)


# --- ColumnRank: exact ordering by reparameterization, no strength anywhere ----

from tahr.constraints import (  # noqa: E402
    ColumnRank,
    apply_reparameterizations,
    invert_reparameterizations,
)

_RANK_LINES = ["HI_1215", "NaI_5891", "OI_1355"]
_RANK_BOUNDS = {"N_HI": (1e12, 1e20), "N_NaI": (1e9, 1e14),
                "N_OI": (1e11, 1e17), "v": (-100.0, 100.0)}


def _rank_abs(hi, na, oi, v):
    return build_voigt_absorber(
        line_tempnames=_RANK_LINES, z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 8.0},
        N_initial={"HI": hi, "NaI": na, "OI": oi}, v_initial=v, bounds=_RANK_BOUNDS)


def _rank_pipe(triples):
    return AbsorptionPipeline(absorbers=tuple(_rank_abs(*t) for t in triples),
                              continuum=None, lsf=IdentityLSF())


def _cols(pipeline, ion):
    from tahr.bijectors import log_bounded
    out = []
    for a in pipeline.absorbers:
        j = list(a.distinct_ions).index(ion)
        out.append(float(log_bounded(a.N_raw_per_ion[j],
                                     jnp.asarray(a.N_lo_per_ion)[j],
                                     jnp.asarray(a.N_hi_per_ion)[j])))
    return out


_RANK = ColumnRank(ions=("NaI", "HI", "OI"), components=(0, 1, 2))
_ORDERED = [(1e17, 1e10, 1e13, 0.0), (1e18, 1e11, 1e14, 30.0), (1e19, 1e12, 1e15, 60.0)]
_BACKWARDS = [(1e19, 1e10, 1e15, 0.0), (1e18, 1e11, 1e14, 30.0), (1e17, 1e12, 1e13, 60.0)]


def test_column_rank_round_trips_an_ordered_pipeline_exactly():
    pipe = _rank_pipe(_ORDERED)
    back = apply_reparameterizations([_RANK], invert_reparameterizations([_RANK], pipe))
    wave = jnp.asarray(np.linspace(1213.0, 1360.0, 2000))
    assert np.max(np.abs(np.asarray(pipe(wave)) - np.asarray(back(wave)))) == 0.0
    for ion in ("NaI", "HI", "OI"):
        np.testing.assert_allclose(_cols(back, ion), _cols(pipe, ion), rtol=1e-12)


def test_column_rank_projects_a_backwards_start_without_collapsing_it():
    """Regression: inverting a DESCENDING input clips z to 1e-9, which saturates the
    seed into a zero-gradient region and leaves every column tied on the first one.
    Sorting first keeps the spread, so LM has somewhere to move."""
    fixed = apply_reparameterizations(
        [_RANK], invert_reparameterizations([_RANK], _rank_pipe(_BACKWARDS)))
    for ion in ("NaI", "HI", "OI"):
        c = _cols(fixed, ion)
        assert all(np.diff(c) > 0), f"{ion} not strictly ascending: {c}"
        assert max(c) / min(c) > 10.0, f"{ion} collapsed to a near-tie: {c}"


def _rank_data():
    truth = _rank_pipe([(1e17, 1e10, 1e13, 0.0), (3e18, 1e11, 1e14, 30.0),
                        (2e19, 1e12, 1e15, 60.0)])
    wave = np.linspace(1213.0, 1360.0, 3000)
    rng = np.random.default_rng(0)
    spec = Spectrum.from_arrays(
        wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0, 0.01, wave.size),
        0.01 * np.ones_like(wave))
    win = LineWindowSet.uniform(tempnames=_RANK_LINES, z=0.0, vmin=-150.0, vmax=200.0)
    return spec, win


def test_column_rank_is_enforced_exactly_from_a_backwards_start():
    """No strength, no margin -- an out-of-order state is unreachable, not costly."""
    spec, win = _rank_data()
    start = _rank_pipe(_BACKWARDS)
    res = least_squares_fit(start, spec, win, max_steps=200, constraints=[_RANK])
    for ion in ("NaI", "HI", "OI"):
        c = _cols(res.pipeline, ion)
        assert all(np.diff(c) > 0), f"{ion} came back out of order: {c}"


def test_unconstrained_control_does_come_back_out_of_order():
    """Proves the previous test is testing something."""
    spec, win = _rank_data()
    res = least_squares_fit(_rank_pipe(_BACKWARDS), spec, win, max_steps=200)
    assert not all(np.diff(_cols(res.pipeline, "HI")) > 0)


def test_column_rank_result_pipeline_reproduces_the_fit():
    """The returned pipeline must hold real columns, not seeds -- otherwise
    result.pipeline(wave) would not be the model that was fitted."""
    spec, win = _rank_data()
    res = least_squares_fit(_rank_pipe(_ORDERED), spec, win, max_steps=60,
                            constraints=[_RANK])
    model = np.asarray(res.pipeline(jnp.asarray(spec.wave_aa)))
    assert np.all(np.isfinite(model)) and model.min() >= -1e-9 and model.max() <= 1.5
    summ = physical_summary(res)
    np.testing.assert_allclose(
        [summ[f"absorber_{k}_N_HI"]["value"] for k in range(3)],
        _cols(res.pipeline, "HI"), rtol=1e-9)
    assert all(np.isfinite(summ[f"absorber_{k}_N_HI"]["sigma"]) for k in range(3))


def test_column_rank_rejects_unequal_bounds_and_missing_ions():
    a0 = _rank_abs(1e17, 1e10, 1e13, 0.0)
    a1 = build_voigt_absorber(
        line_tempnames=_RANK_LINES, z=0.0,
        broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 8.0},
        N_initial={"HI": 1e18, "NaI": 1e11, "OI": 1e14}, v_initial=30.0,
        bounds={**_RANK_BOUNDS, "N_HI": (1e13, 1e19)})       # different N(HI) box
    pipe = AbsorptionPipeline(absorbers=(a0, a1), continuum=None, lsf=IdentityLSF())
    with pytest.raises(ValueError, match="different N bounds"):
        ColumnRank(ions=("HI",)).apply(pipe)
    with pytest.raises(ValueError, match="not in absorber"):
        ColumnRank(ions=("OVI",)).apply(_rank_pipe(_ORDERED))
    with pytest.raises(ValueError, match="out of range"):
        ColumnRank(ions=("HI",), components=(0, 9)).apply(_rank_pipe(_ORDERED))


def test_column_rank_escapes_a_tied_start():
    """Regression for a silent, believable failure.

    build_absorber_components gives every component the SAME N_initial, so the
    default start is exactly tied. ordered_x_to_y_group floors z at 1e-9, which put
    the seed at -20.7 where the sigmoid gradient is ~1e-9; LM could not move it and
    converged with every ranked ion collapsed to one value. That reads as "the data
    reject this ordering" when it is purely the starting point.

    Asserted here: a tied start yields seeds with a USABLE gradient. Whether the fit
    then separates them depends on the data, which
    test_column_rank_is_enforced_exactly_from_a_backwards_start covers.
    """
    import math

    from tahr.constraints import _SEED_CLIP_HI, _SEED_CLIP_LO
    from tahr.mcmc.ordering import ordered_x_to_y_group

    rank2 = ColumnRank(ions=("NaI", "HI", "OI"), components=(0, 1))
    tied = _rank_pipe([(1e18, 1e11, 1e14, 0.0), (1e18, 1e11, 1e14, 30.0)])
    started = apply_reparameterizations(
        [rank2], invert_reparameterizations([rank2], tied))
    for ion in ("NaI", "HI", "OI"):
        c = _cols(started, ion)
        assert c[1] > c[0], f"{ion} start not strictly ordered: {c}"
        assert c[1] / c[0] > 1.001, f"{ion} start still effectively tied: {c}"

    # the seed itself must sit where the sigmoid still has slope
    cols = jnp.asarray([1e18, 1e18])
    raw = ordered_x_to_y_group(jnp.log(cols), math.log(1e12), math.log(1e20))
    assert float(raw[1]) < _SEED_CLIP_LO, "precondition: unclipped seed is floored"
    z = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(raw), _SEED_CLIP_LO, _SEED_CLIP_HI)))
    assert (z * (1 - z)).min() > 1e-3, "clipped seed still has a dead gradient"
