"""Tests for tahr.continuum."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline as ScipyCubicSpline

from tahr._constants import C_KMS
from tahr.atomic import CATALOG
from tahr.bijectors import bounded
from tahr.continuum import (
    ContinuumMosaic,
    ContinuumPiece,
    _cubic_spline_eval,
    _natural_cubic_spline_eval,
    mosaic_from_windows,
    piece_from_spectrum,
)
from tahr.spectrum import Spectrum
from tahr.windows import LineWindowSet


def _make_spectrum(wave_min=1530.0, wave_max=1540.0, n=1000, flux_func=None):
    wave = np.linspace(wave_min, wave_max, n)
    flux = np.ones(n) if flux_func is None else flux_func(wave)
    sigma = 0.02 * np.ones(n)
    return Spectrum.from_arrays(wave, flux, sigma)


def test_piece_zero_outside_domain():
    spec = _make_spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.57,
        velocity_domain_kms=(-200.0, 200.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    # Wave well outside the piece's domain
    wave_far = jnp.asarray([1000.0, 2000.0])
    dev = piece(wave_far)
    np.testing.assert_allclose(np.asarray(dev), 0.0)


def test_piece_returns_unity_with_unit_init_inside_domain():
    spec = _make_spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.57,
        velocity_domain_kms=(-200.0, 200.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    lam_c = 977.0 * 1.57
    wave_inside = jnp.linspace(lam_c - 0.5, lam_c + 0.5, 51)
    dev = piece(wave_inside)
    # With all knot values = 1.0, deviation is ~0
    np.testing.assert_allclose(np.asarray(dev), 0.0, atol=1e-10)


def test_mosaic_sums_pieces():
    spec = _make_spectrum()
    p1 = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5,
        velocity_domain_kms=(-100.0, 100.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    p2 = piece_from_spectrum(
        spec,
        rest_wavelength_aa=1000.0,
        z=0.5,
        velocity_domain_kms=(-100.0, 100.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    mosaic = ContinuumMosaic(pieces=(p1, p2))
    wave = jnp.linspace(1400.0, 1550.0, 200)
    cont = mosaic(wave)
    # With unit init, mosaic ≈ 1 everywhere
    np.testing.assert_allclose(np.asarray(cont), 1.0, atol=1e-10)


def test_overlap_warning():
    spec = _make_spectrum()
    p1 = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5,
        velocity_domain_kms=(-500.0, 500.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    p2 = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,  # same!
        z=0.5,
        velocity_domain_kms=(-300.0, 300.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    with pytest.warns(UserWarning, match="overlap"):
        ContinuumMosaic(pieces=(p1, p2))


def test_local_median_init_grabs_flux():
    """If the flux is 0.9 around the rest-wave, init values should be near 0.9."""
    flux_func = lambda w: 0.9 * np.ones_like(w)  # noqa: E731
    spec = _make_spectrum(wave_min=1400.0, wave_max=1600.0, n=2000, flux_func=flux_func)
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5717,  # observed center ≈ 1535
        velocity_domain_kms=(-200.0, 200.0),
        n_interior_knots=3,
        coef_bounds=(0.5, 1.5),
        anchor_edges=True,
        init="local_median",
    )
    # Evaluate at the rest-wave center observed; expect continuum near 0.9
    lam_c = 977.0 * 1.5717
    wave = jnp.asarray([lam_c])
    cont_dev = piece(wave)
    cont_total = 1.0 + np.asarray(cont_dev)
    assert abs(cont_total[0] - 0.9) < 0.05


def test_piece_differentiable():
    spec = _make_spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.57,
        velocity_domain_kms=(-100.0, 100.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    lam_c = 977.0 * 1.57
    wave = jnp.linspace(lam_c - 0.5, lam_c + 0.5, 50)

    def loss(p):
        return p(wave).sum()

    g = jax.grad(loss)(piece)
    # knot_loc_raw and knot_coef_raw gradients should be finite
    assert jnp.all(jnp.isfinite(g.knot_loc_raw))
    assert jnp.all(jnp.isfinite(g.knot_coef_raw))


def test_mosaic_differentiable():
    spec = _make_spectrum()
    p1 = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5,
        velocity_domain_kms=(-100.0, 100.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
    )
    mosaic = ContinuumMosaic(pieces=(p1,))
    wave = jnp.linspace(1450.0, 1480.0, 50)

    def loss(m):
        return m(wave).sum()

    g = jax.grad(loss)(mosaic)
    leaves = jax.tree_util.tree_leaves(g)
    for leaf in leaves:
        if hasattr(leaf, "shape") and leaf.dtype.kind == "f":
            assert jnp.all(jnp.isfinite(leaf))


def test_piece_n_interior_zero_is_acceptable():
    """anchor_edges=True with n_interior_knots=0 → 2 anchored knots, spline degenerates to linear."""
    spec = _make_spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5,
        velocity_domain_kms=(-100.0, 100.0),
        n_interior_knots=0,
        anchor_edges=True,
        init="unity",
    )
    lam_c = 977.0 * 1.5
    wave = jnp.linspace(lam_c - 0.5, lam_c + 0.5, 30)
    dev = piece(wave)
    assert jnp.all(jnp.isfinite(dev))


# ---- Tests for the natural cubic spline implementation ----


def test_natural_spline_matches_scipy_for_known_curve():
    """Compare against scipy.interpolate.CubicSpline(bc_type='natural') on a smooth curve."""
    x = jnp.linspace(0.0, 10.0, 7)
    y = jnp.sin(x)
    x_query = jnp.linspace(0.5, 9.5, 200)

    our_vals = np.asarray(_natural_cubic_spline_eval(x_query, x, y))
    sci = ScipyCubicSpline(np.asarray(x), np.asarray(y), bc_type="natural", extrapolate=False)
    sci_vals = sci(np.asarray(x_query))

    np.testing.assert_allclose(our_vals, sci_vals, rtol=1e-10, atol=1e-12)


def test_clamped_spline_matches_scipy_for_known_curve():
    """Compare against scipy.interpolate.CubicSpline(bc_type='clamped') — i.e., zero slope
    at both endpoints. This is the boundary condition the legacy Astropy continuum
    uses (via make_interp_spline(bc_type='clamped'))."""
    x = jnp.linspace(0.0, 10.0, 7)
    y = jnp.sin(x)
    x_query = jnp.linspace(0.5, 9.5, 200)

    our_vals = np.asarray(_cubic_spline_eval(x_query, x, y, bc_type="clamped"))
    sci = ScipyCubicSpline(np.asarray(x), np.asarray(y), bc_type="clamped", extrapolate=False)
    sci_vals = sci(np.asarray(x_query))

    np.testing.assert_allclose(our_vals, sci_vals, rtol=1e-10, atol=1e-12)


def test_clamped_spline_zero_slope_at_edges():
    """Numerical first derivative at edges should be ~0 for a clamped spline."""
    x = jnp.linspace(0.0, 10.0, 5)
    y = jnp.array([0.1, 0.7, 1.3, 0.5, 0.2])

    eps = 1e-4
    # Slope at left edge
    s_at_lo = float(_cubic_spline_eval(jnp.array([x[0]]), x, y, bc_type="clamped")[0])
    s_at_lo_plus = float(_cubic_spline_eval(jnp.array([x[0] + eps]), x, y, bc_type="clamped")[0])
    deriv_lo = (s_at_lo_plus - s_at_lo) / eps
    # Slope at right edge
    s_at_hi = float(_cubic_spline_eval(jnp.array([x[-1]]), x, y, bc_type="clamped")[0])
    s_at_hi_minus = float(_cubic_spline_eval(jnp.array([x[-1] - eps]), x, y, bc_type="clamped")[0])
    deriv_hi = (s_at_hi - s_at_hi_minus) / eps

    assert abs(deriv_lo) < 1e-3, f"left-edge slope {deriv_lo} should be ~0 for clamped"
    assert abs(deriv_hi) < 1e-3, f"right-edge slope {deriv_hi} should be ~0 for clamped"


def test_clamped_spline_differentiable():
    """Gradients through clamped spline are finite (the larger linear-solve doesn't break grad)."""
    x = jnp.array([0.0, 1.0, 2.5, 4.0, 6.0])
    y = jnp.array([0.1, 0.5, 0.7, 0.3, 0.9])
    x_query = jnp.linspace(0.5, 5.5, 30)

    def loss(x_k, y_k):
        return _cubic_spline_eval(x_query, x_k, y_k, bc_type="clamped").sum()

    g_x, g_y = jax.grad(loss, argnums=(0, 1))(x, y)
    assert jnp.all(jnp.isfinite(g_x))
    assert jnp.all(jnp.isfinite(g_y))


def test_clamped_spline_jit_compatible():
    """The clamped spline can be jit-compiled with bc_type as static."""
    x = jnp.linspace(0.0, 10.0, 5)
    y = jnp.array([0.1, 0.7, 1.3, 0.5, 0.2])
    x_query = jnp.linspace(0.5, 9.5, 100)

    @jax.jit
    def f(x, y, xq):
        return _cubic_spline_eval(xq, x, y, bc_type="clamped")

    out = f(x, y, x_query)
    out_eager = _cubic_spline_eval(x_query, x, y, bc_type="clamped")
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_eager), rtol=1e-12)


def test_continuum_piece_with_clamped_bc():
    """ContinuumPiece can be built with bc_type='clamped' and is grad-safe."""
    spec = _make_spectrum()
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5,
        velocity_domain_kms=(-200.0, 200.0),
        n_interior_knots=2,
        anchor_edges=True,
        init="unity",
        bc_type="clamped",
    )
    assert piece.bc_type == "clamped"
    lam_c = 977.0 * 1.5
    wave = jnp.linspace(lam_c - 0.5, lam_c + 0.5, 50)
    dev = piece(wave)
    assert jnp.all(jnp.isfinite(dev))
    # Grad smoke check
    g = jax.grad(lambda p: p(wave).sum())(piece)
    assert jnp.all(jnp.isfinite(g.knot_coef_raw))
    assert jnp.all(jnp.isfinite(g.knot_loc_raw))


def test_natural_spline_interpolates_knot_values_exactly():
    """At the knots, s(x_i) = y_i exactly."""
    x = jnp.linspace(0.0, 5.0, 6)
    y = jnp.array([0.2, 0.7, 1.1, 0.9, 1.3, 0.4])
    vals_at_knots = np.asarray(_natural_cubic_spline_eval(x, x, y))
    np.testing.assert_allclose(vals_at_knots, np.asarray(y), atol=1e-12)


def test_natural_spline_is_cubic_not_linear():
    """If our spline were piecewise linear, the second derivative would be zero everywhere
    inside segments (and undefined at knots). A true cubic has non-zero second derivative
    where y has curvature."""
    x = jnp.linspace(0.0, 2.0 * np.pi, 6)
    y = jnp.sin(x)
    x_mid = jnp.linspace(0.5, 5.5, 50)
    # Numerical second derivative via central differences
    h = 1e-3
    s_plus = _natural_cubic_spline_eval(x_mid + h, x, y)
    s_minus = _natural_cubic_spline_eval(x_mid - h, x, y)
    s_center = _natural_cubic_spline_eval(x_mid, x, y)
    second_deriv = (s_plus - 2.0 * s_center + s_minus) / (h * h)
    # For y = sin(x), true s'' ≈ -sin(x_mid); spline should approximate this
    expected = -np.sin(np.asarray(x_mid))
    # Loose tolerance because n=6 knots can't fit sin exactly
    np.testing.assert_allclose(np.asarray(second_deriv), expected, atol=0.5)
    # Critical: second derivative is NOT identically zero (which it would be for linear)
    assert np.max(np.abs(np.asarray(second_deriv))) > 0.1


def test_natural_spline_two_knots_is_linear():
    """With only two knots, natural BC forces M=0 everywhere → spline is linear."""
    x = jnp.array([0.0, 10.0])
    y = jnp.array([2.0, 12.0])
    x_query = jnp.linspace(0.0, 10.0, 11)
    vals = np.asarray(_natural_cubic_spline_eval(x_query, x, y))
    # Linear interpolation: y = 2 + x
    expected = 2.0 + np.asarray(x_query)
    np.testing.assert_allclose(vals, expected, atol=1e-12)


def test_natural_spline_differentiable_through_knot_positions():
    """Gradients w.r.t. knot positions and values are finite."""
    x = jnp.array([0.0, 1.0, 2.5, 4.0, 6.0])
    y = jnp.array([0.1, 0.5, 0.7, 0.3, 0.9])
    x_query = jnp.linspace(0.5, 5.5, 30)

    def loss(x_k, y_k):
        return _natural_cubic_spline_eval(x_query, x_k, y_k).sum()

    g_x, g_y = jax.grad(loss, argnums=(0, 1))(x, y)
    assert jnp.all(jnp.isfinite(g_x))
    assert jnp.all(jnp.isfinite(g_y))


def test_natural_spline_jit_matches_eager():
    x = jnp.linspace(0.0, 10.0, 5)
    y = jnp.array([0.1, 0.7, 1.3, 0.5, 0.2])
    x_query = jnp.linspace(0.5, 9.5, 100)
    eager = _natural_cubic_spline_eval(x_query, x, y)
    jit_fn = jax.jit(_natural_cubic_spline_eval)
    fast = jit_fn(x_query, x, y)
    np.testing.assert_allclose(np.asarray(eager), np.asarray(fast), rtol=1e-12)


def test_pieces_at_distant_redshifts_dont_mix():
    """Two continuum pieces at very different observed wavelengths must not contaminate
    each other. This is the "box function" feature: each piece's deviation is exactly
    zero outside its own observed-frame domain, so the mosaic value at λ inside piece A's
    domain depends only on piece A — piece B contributes nothing even with very wild knot
    coefficient values.
    """
    import equinox as eqx

    spec_a = _make_spectrum(wave_min=1200.0, wave_max=1240.0, n=2000)
    spec_b = _make_spectrum(wave_min=2400.0, wave_max=2440.0, n=2000)
    # Cover the whole 1200-2440 range
    wave = np.linspace(1200.0, 2440.0, 5000)
    spec_full = Spectrum.from_arrays(wave, np.ones_like(wave), 0.02 * np.ones_like(wave))

    piece_a = piece_from_spectrum(
        spec_full,
        rest_wavelength_aa=1215.67,
        z=0.0,  # observed center ≈ 1215.67
        velocity_domain_kms=(-500.0, 500.0),
        n_interior_knots=2,
        coef_bounds=(0.5, 1.5),
        anchor_edges=True,
        init="unity",
    )
    piece_b = piece_from_spectrum(
        spec_full,
        rest_wavelength_aa=1215.67,
        z=1.0,  # observed center ≈ 2431.34
        velocity_domain_kms=(-500.0, 500.0),
        n_interior_knots=2,
        coef_bounds=(0.5, 1.5),
        anchor_edges=True,
        init="unity",
    )

    # Verify the two pieces don't overlap in observed wavelength
    lo_a, hi_a = piece_a._domain_aa()
    lo_b, hi_b = piece_b._domain_aa()
    assert hi_a < lo_b, f"piece A {(lo_a, hi_a)} overlaps piece B {(lo_b, hi_b)}"

    mosaic = ContinuumMosaic(pieces=(piece_a, piece_b))

    # Perturb piece B's knot coefs to wild values to make sure they DON'T leak into A.
    perturbed_coef_raw = jnp.array([10.0, -10.0, 8.0, -6.0])  # length 4: 2 interior + 2 anchors
    mosaic_perturbed = eqx.tree_at(
        lambda m: m.pieces[1].knot_coef_raw, mosaic, perturbed_coef_raw
    )

    # Sample inside piece A's domain
    wave_in_a = jnp.linspace(lo_a + 0.01, hi_a - 0.01, 200)
    cont_unperturbed = np.asarray(mosaic(wave_in_a))
    cont_perturbed = np.asarray(mosaic_perturbed(wave_in_a))
    # They must be IDENTICAL inside piece A's domain — piece B doesn't influence A.
    np.testing.assert_allclose(cont_perturbed, cont_unperturbed, atol=1e-14)

    # Sample inside piece B's domain — perturbation MUST change the continuum.
    wave_in_b = jnp.linspace(lo_b + 0.01, hi_b - 0.01, 200)
    cont_b_unperturbed = np.asarray(mosaic(wave_in_b))
    cont_b_perturbed = np.asarray(mosaic_perturbed(wave_in_b))
    assert not np.allclose(cont_b_unperturbed, cont_b_perturbed)

    # Sample at wavelengths between the two pieces (in the gap) — continuum is exactly 1.
    wave_gap = jnp.linspace(hi_a + 1.0, lo_b - 1.0, 200)
    cont_gap = np.asarray(mosaic_perturbed(wave_gap))
    np.testing.assert_allclose(cont_gap, 1.0, atol=1e-14)


def test_continuum_piece_is_cubic_through_knots():
    """The full ContinuumPiece (going through monotone_increasing + bounded + spline)
    should still produce a smooth, non-linear curve when knot values differ noticeably."""
    spec = _make_spectrum(wave_min=1500.0, wave_max=1700.0, n=3000)
    piece = piece_from_spectrum(
        spec,
        rest_wavelength_aa=977.0,
        z=0.5717,  # observed center ≈ 1535
        velocity_domain_kms=(-2000.0, 2000.0),
        n_interior_knots=3,
        coef_bounds=(0.85, 1.15),
        anchor_edges=True,
        init="unity",
    )
    # Perturb the knot coefficients so the spline has actual curvature
    new_coef_raw = jnp.array([2.0, -2.0, 2.0, -2.0, 2.0])  # length 5: 3 interior + 2 anchors
    import equinox as eqx

    piece2 = eqx.tree_at(lambda p: p.knot_coef_raw, piece, new_coef_raw)

    lam_c = 977.0 * 1.5717
    wave_inside = jnp.linspace(lam_c - 5.0, lam_c + 5.0, 200)
    cont = 1.0 + piece2(wave_inside)
    # Second derivative is non-zero across the spline → not linear
    h = float(wave_inside[1] - wave_inside[0])
    second_deriv = np.diff(np.asarray(cont), n=2) / (h * h)
    assert np.max(np.abs(second_deriv)) > 1e-4


# --- mosaic_from_windows ------------------------------------------------------


def test_mosaic_from_windows_one_piece_per_window():
    spec = _make_spectrum(1520.0, 1545.0, 3000)  # SiII_1526 ~1526.7 Å
    win = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=200.0)
    mosaic = mosaic_from_windows(spec, win, n_interior_knots=2, domain_pad_kms=100.0)
    assert len(mosaic.pieces) == 1
    assert mosaic.pieces[0].n_interior_knots == 2


def test_mosaic_from_windows_merges_overlapping_doublet():
    z = 0.0
    c = [CATALOG.lookup(t).lam0_aa for t in ("NaI_5891", "NaI_5897")]
    spec = _make_spectrum(min(c) - 10.0, max(c) + 10.0, 4000)
    win = LineWindowSet.per_line(tempnames=["NaI_5891", "NaI_5897"], z=z, default_half_kms=200.0)
    # padded domains of the ~6 Å-separated doublet overlap → a single shared piece
    mosaic = mosaic_from_windows(spec, win, n_interior_knots=3, domain_pad_kms=150.0)
    assert len(mosaic.pieces) == 1


def test_mosaic_from_windows_per_tempname_knots_and_bc():
    spec = _make_spectrum(1520.0, 1545.0, 3000)
    win = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=200.0)
    mosaic = mosaic_from_windows(
        spec, win, n_interior_knots={"SiII_1526": 4}, bc_type="clamped"
    )
    assert mosaic.pieces[0].n_interior_knots == 4
    assert mosaic.pieces[0].bc_type == "clamped"


def test_mosaic_from_windows_local_scale_seeds_at_flux_level():
    spec = _make_spectrum(1520.0, 1545.0, 3000, flux_func=lambda w: 1000.0 + 0.0 * w)
    win = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=200.0)
    mosaic = mosaic_from_windows(
        spec, win, scale="local", init="local_median", n_interior_knots=2
    )
    p = mosaic.pieces[0]
    vals = np.asarray(bounded(p.knot_coef_raw, p.coef_bounds[0], p.coef_bounds[1]))
    # bounds and node inits scaled to the ~1000 flux level, not unity
    assert p.coef_bounds[0] > 100.0
    assert np.all(vals > 500.0)


def test_mosaic_from_windows_unknown_scale_raises():
    spec = _make_spectrum(1520.0, 1545.0, 3000)
    win = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=200.0)
    with pytest.raises(ValueError, match="scale"):
        mosaic_from_windows(spec, win, scale="bogus")


def test_mosaic_from_windows_local_fit_recovers_continuum_with_lsf():
    """Raw-scale data + a Gaussian LSF: the simultaneous continuum + line fit recovers
    both, with no window-edge artifact (validates domain padding + pad_mode)."""
    from tahr import (
        AbsorptionPipeline,
        build_gaussian_lsf,
        build_voigt_absorber,
        least_squares_fit,
    )

    z = 0.0
    c = CATALOG.lookup("NaI_5891").lam0_aa
    wave = np.linspace(c - 8.0, c + 8.0, 3000)
    level = 1000.0 + 1.0 * (wave - wave.mean())
    bounds = {"N_NaI": (1e10, 1e15), "v": (-50, 50), "T": (1e3, 1e5), "b_other": (1, 40)}
    truth = AbsorptionPipeline(
        absorbers=(
            build_voigt_absorber(
                ["NaI_5891"],
                z=z,
                broadening_spec={"kind": "thermal", "T_initial": 5e3, "b_other_initial": 8.0},
                N_initial={"NaI": 5e12},
                v_initial=0.0,
                bounds=bounds,
            ),
        ),
        continuum=None,
        lsf=build_gaussian_lsf(wave, LineWindowSet(), fwhm_kms=8.0),
    )
    flux = level * np.asarray(truth(jnp.asarray(wave)))
    sp = Spectrum.from_arrays(wave, flux, np.full_like(wave, 5.0))
    win = LineWindowSet.per_line(tempnames=["NaI_5891"], z=z, default_half_kms=200.0)
    cont = mosaic_from_windows(sp, win, scale="local", n_interior_knots=3, init="local_median")
    lsf = build_gaussian_lsf(wave, win, fwhm_kms=8.0, pad_mode="edge")
    init = AbsorptionPipeline(
        absorbers=(
            build_voigt_absorber(
                ["NaI_5891"],
                z=z,
                broadening_spec={"kind": "thermal", "T_initial": 1e4, "b_other_initial": 12.0},
                N_initial={"NaI": 1e12},
                v_initial=5.0,
                bounds=bounds,
            ),
        ),
        continuum=cont,
        lsf=lsf,
    )
    res = least_squares_fit(init, sp, win, max_steps=200)
    model = np.asarray(res.pipeline(jnp.asarray(wave)))
    tl = c * (1.0 + 150.0 / C_KMS)
    i = int(np.argmin(np.abs(wave - tl)))
    assert abs(model[i] - flux[i]) < 0.03 * level[i]


def _raw_flux_piece(level, wave, n_interior=3):
    """A piece whose knots sit at ``level`` (flux-density scale, not ~1)."""
    spec = Spectrum.from_arrays(wave, np.full_like(wave, level),
                                np.full_like(wave, 0.02 * level))
    return piece_from_spectrum(
        spec, rest_wavelength_aa=float(np.mean(wave)), z=0.0,
        velocity_domain_kms=(-400.0, 400.0), n_interior_knots=n_interior,
        coef_bounds=(0.7 * level, 1.3 * level), init="local_median")


@pytest.mark.parametrize("level", [1.0, 1e-3, 1.5e-15])
def test_mosaic_equals_piece_spline_at_any_flux_scale(level):
    """A pixel covered by exactly one piece must return that piece's spline value.

    Regression: the mosaic used to compute ``1 + Σ (spline - 1)``. For raw
    flux-density data (~1e-15) the intermediate lands next to 1.0, where doubles
    are spaced 1.11e-16, so the result was quantized to ~7% of its own value —
    and since a real continuum can vary by less than one such step across a
    piece, the continuum came out FLAT and could not fit any slope.
    """
    wave = np.linspace(1530.0, 1545.0, 400)
    piece = _raw_flux_piece(level, wave)
    mosaic = ContinuumMosaic(pieces=(piece,))
    wj = jnp.asarray(wave)
    vals, in_window = piece.value_and_window(wj)
    inw = np.asarray(in_window)
    assert inw.sum() > 20                             # the domain covers real pixels
    got = np.asarray(mosaic(wj))
    np.testing.assert_allclose(got[inw], np.asarray(vals)[inw], rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(got[~inw], 1.0, rtol=0.0, atol=0.0)   # baseline outside


def test_mosaic_matches_affine_decomposition_at_raw_flux_scale():
    """The direct forward model must equal the marginalization's design matrix.

    ``continuum_affine_parts`` builds ``c0 + B @ v``; the mosaic must agree
    exactly, or the marginalized fit optimizes a different model than the one
    that gets plotted (which is precisely how the quantization bug surfaced).
    """
    from tahr.linear_marginal import continuum_affine_parts

    level = 1.5e-15
    wave = np.linspace(1528.0, 1548.0, 600)
    mosaic = ContinuumMosaic(pieces=(_raw_flux_piece(level, wave),))
    wj = jnp.asarray(wave)
    c0, B = continuum_affine_parts(mosaic, wj)
    v = np.asarray(bounded(mosaic.pieces[0].knot_coef_raw,
                           float(mosaic.pieces[0].coef_bounds[0]),
                           float(mosaic.pieces[0].coef_bounds[1])))
    affine = np.asarray(c0) + np.asarray(B) @ v
    direct = np.asarray(mosaic(wj))
    np.testing.assert_allclose(direct, affine, rtol=1e-13, atol=0.0)


def test_mosaic_overlapping_pieces_still_sum_deviations():
    """Regrouping must not change semantics where two pieces overlap."""
    wave = np.linspace(1530.0, 1540.0, 300)
    spec = _make_spectrum(1530.0, 1540.0, 300)
    p1 = piece_from_spectrum(spec, rest_wavelength_aa=1534.0, z=0.0,
                             velocity_domain_kms=(-400.0, 400.0), n_interior_knots=2)
    p2 = piece_from_spectrum(spec, rest_wavelength_aa=1536.0, z=0.0,
                             velocity_domain_kms=(-400.0, 400.0), n_interior_knots=2)
    with pytest.warns(UserWarning):
        mosaic = ContinuumMosaic(pieces=(p1, p2))
    wj = jnp.asarray(wave)
    expected = 1.0 + np.asarray(p1(wj)) + np.asarray(p2(wj))   # deviation-sum form
    np.testing.assert_allclose(np.asarray(mosaic(wj)), expected, rtol=1e-12, atol=1e-15)


# --- mosaic_from_windows: the scale="local" level at low S/N -----------------------


def _poisson_spectrum(rate, bkg, *, n=200_000, seed=0, calib=1e-15):
    """O VI 1031.9 at z=0 on a flat continuum of ``rate`` counts/px over a background
    of ``bkg`` counts/px, background-subtracted (zero-count pixels go negative) and
    flux-calibrated, with a smoothed (constant) error — the FUSE LiF regime.
    Returns ``(spectrum, windows, truth)``."""
    lam0 = CATALOG.lookup("OVI_1031").lam0_aa
    wave = lam0 * (1.0 + np.linspace(-450.0, 450.0, n) / C_KMS)
    v = (wave / lam0 - 1.0) * C_KMS
    transmission = np.exp(-3.0 * np.exp(-((v / 30.0) ** 2)))
    counts = np.random.default_rng(seed).poisson(rate * transmission + bkg)
    flux = (counts - bkg) * calib
    sigma = np.full(n, np.sqrt(rate + bkg) * calib)
    win = LineWindowSet.per_line(tempnames=["OVI_1031"], z=0.0, default_half_kms=200.0)
    return Spectrum.from_arrays(wave, flux, sigma), win, rate * calib


def _out_of_core(spec, core_kms=150.0):
    v = (spec.wave_aa / CATALOG.lookup("OVI_1031").lam0_aa - 1.0) * C_KMS
    return (np.abs(v) > core_kms) & (np.abs(v) <= 350.0)   # 200 km/s window + 150 pad


def _box_centre(piece):
    return 0.5 * (piece.coef_bounds[0] + piece.coef_bounds[1])


@pytest.mark.parametrize("rate,bkg", [(0.5, 0.7), (0.7, 0.5), (1.0, 0.4)])
def test_local_level_p90_high_median_low_mean_unbiased_at_low_counts(rate, bkg):
    """At ~0.5-1 count/px with 25-30% zero-count pixels the 90th-percentile level is
    set by the noise (its box excludes the continuum), the out-of-core median is
    biased low, and level="mean" is within a few % — box centre and Gaussian prior
    centre alike."""
    from tahr.linear_marginal import ContinuumPrior, continuum_prior_arrays

    spec, win, truth = _poisson_spectrum(rate, bkg)
    assert 0.2 < np.mean(spec.flux < 0) < 0.35

    p90 = mosaic_from_windows(spec, win, scale="local").pieces[0]
    assert _box_centre(p90) / truth > 1.5
    assert p90.coef_bounds[0] > truth                  # the (0.7, 1.3) box excludes truth

    assert np.median(spec.flux[_out_of_core(spec)]) / truth < 0.85

    mean = mosaic_from_windows(spec, win, scale="local", level="mean")
    piece = mean.pieces[0]
    assert abs(_box_centre(piece) / truth - 1.0) < 0.03
    assert piece.coef_bounds[0] < truth < piece.coef_bounds[1]
    mu, _, _ = continuum_prior_arrays(mean, ContinuumPrior(sigma_frac=0.08))
    assert np.all(np.abs(mu / truth - 1.0) < 0.03)
    # knots seeded flat at the level, not at a noise-set local percentile
    vals = np.asarray(bounded(piece.knot_coef_raw, *piece.coef_bounds))
    np.testing.assert_allclose(vals, _box_centre(piece), rtol=1e-9)

    auto = mosaic_from_windows(spec, win, scale="local", level="auto").pieces[0]
    assert auto.coef_bounds == piece.coef_bounds
    np.testing.assert_array_equal(np.asarray(auto.knot_coef_raw),
                                  np.asarray(piece.knot_coef_raw))


def test_local_level_high_snr_unchanged():
    """At S/N 40 the default stays the 90th percentile of the domain bit-for-bit
    (existing fits reproduce), level="auto" picks it, and both it and the mean
    sit on the continuum."""
    lam0 = CATALOG.lookup("OVI_1031").lam0_aa
    wave = lam0 * (1.0 + np.linspace(-450.0, 450.0, 4000) / C_KMS)
    v = (wave / lam0 - 1.0) * C_KMS
    truth = 2.0e-14
    clean = truth * np.exp(-3.0 * np.exp(-((v / 30.0) ** 2)))
    flux = clean + np.random.default_rng(3).normal(0.0, truth / 40.0, wave.size)
    spec = Spectrum.from_arrays(wave, flux, np.full(wave.size, truth / 40.0))
    win = LineWindowSet.per_line(tempnames=["OVI_1031"], z=0.0, default_half_kms=200.0)

    default = mosaic_from_windows(spec, win, scale="local").pieces[0]
    lo, hi = default._domain_aa()
    f90 = float(np.percentile(flux[(wave >= lo) & (wave <= hi)], 90.0))
    assert default.coef_bounds == (0.7 * f90, 1.3 * f90)
    legacy = piece_from_spectrum(
        spec, rest_wavelength_aa=default.rest_wavelength_aa, z=0.0,
        velocity_domain_kms=default.velocity_domain_kms, n_interior_knots=3,
        coef_bounds=(0.7 * f90, 1.3 * f90), init="local_upper", init_fallback=f90)
    np.testing.assert_array_equal(np.asarray(default.knot_coef_raw),
                                  np.asarray(legacy.knot_coef_raw))

    auto = mosaic_from_windows(spec, win, scale="local", level="auto").pieces[0]
    assert auto.coef_bounds == default.coef_bounds
    np.testing.assert_array_equal(np.asarray(auto.knot_coef_raw),
                                  np.asarray(default.knot_coef_raw))

    assert abs(_box_centre(default) / truth - 1.0) < 0.05
    mean = mosaic_from_windows(spec, win, scale="local", level="mean").pieces[0]
    assert abs(_box_centre(mean) / truth - 1.0) < 0.01


def test_local_level_mean_skips_window_gaps_and_unusable_pixels():
    """A contaminant masked out as a gap between a window's velocity ranges, and
    σ = inf pixels (airglow), do not enter the mean level."""
    lam0 = CATALOG.lookup("OVI_1031").lam0_aa
    wave = lam0 * (1.0 + np.linspace(-500.0, 600.0, 5000) / C_KMS)
    v = (wave / lam0 - 1.0) * C_KMS
    flux = np.where((v > 220.0) & (v < 280.0), 0.0, 1.0e-14)     # saturated interloper
    sigma = np.full(wave.size, 1.0e-16)
    sigma[(v > -330.0) & (v < -280.0)] = np.inf
    flux[(v > -330.0) & (v < -280.0)] = 5.0e-14                    # airglow spike
    spec = Spectrum.from_arrays(wave, flux, sigma)
    win = LineWindowSet.per_line(tempnames=["OVI_1031"], z=0.0, default_half_kms=200.0,
                                 overrides={"OVI_1031": [(-200.0, 200.0), (300.0, 400.0)]})
    piece = mosaic_from_windows(spec, win, scale="local", level="mean",
                                level_core_kms=(-50.0, 50.0)).pieces[0]
    assert _box_centre(piece) == pytest.approx(1.0e-14, rel=1e-12)


def test_local_level_validation():
    spec, win, _ = _poisson_spectrum(0.7, 0.5, n=20_000)
    with pytest.raises(ValueError, match="level"):
        mosaic_from_windows(spec, win, scale="local", level="median")
    with pytest.warns(UserWarning, match="init='local_upper'"):
        mosaic_from_windows(spec, win, scale="local", level="mean", init="local_upper")
    neg = Spectrum.from_arrays(spec.wave_aa, -np.abs(spec.flux), spec.sigma)
    with pytest.raises(ValueError, match="not positive"):
        mosaic_from_windows(neg, win, scale="local", level="mean")
    with pytest.raises(ValueError, match="no usable pixel"):
        mosaic_from_windows(spec, win, scale="local", level="mean", level_core_kms=400.0)
    # level only acts on scale="local"
    a = mosaic_from_windows(spec, win).pieces[0]
    b = mosaic_from_windows(spec, win, level="mean").pieces[0]
    assert a.coef_bounds == b.coef_bounds
